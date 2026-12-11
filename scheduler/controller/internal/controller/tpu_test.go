package controller

import (
	"context"
	"maps"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
	"github.com/openrl-dev/openrl/scheduler/controller/internal/placement"
)

// tpuNode is an enabled four-chip node as GKE's TPU device plugin presents
// it: the chips as an allocatable resource, the accelerator and topology as
// labels, and no ResourceSlice.
func tpuNode(name, accelerator string) []client.Object {
	return tpuNodeOf(name, accelerator, "2x2", 4)
}

func tpuNodeOf(name, accelerator, topology string, chips int64) []client.Object {
	return []client.Object{&corev1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: name, Labels: map[string]string{
			NodeLabelEnabled:        "true",
			NodeLabelTPUAccelerator: accelerator,
			NodeLabelTPUTopology:    topology,
		}},
		Status: corev1.NodeStatus{Allocatable: corev1.ResourceList{
			corev1.ResourceMemory: resource.MustParse("700Gi"),
			TPUResource:           *resource.NewQuantity(chips, resource.DecimalSI),
		}},
	}}
}

func tpuWorker(name, modelID string) *openrlv1alpha1.Workload {
	w := trainerWorker(name, modelID)
	w.Spec.Accelerator.Type = openrlv1alpha1.AcceleratorTypeTPU
	return w
}

// tpuChips is the worker container's TPU request, which must equal its limit.
func tpuChips(t *testing.T, pod *corev1.Pod) int64 {
	t.Helper()
	resources := pod.Spec.Containers[0].Resources
	request, limit := resources.Requests[TPUResource], resources.Limits[TPUResource]
	if !request.Equal(limit) {
		t.Errorf("TPU request %s != limit %s", request.String(), limit.String())
	}
	return request.Value()
}

// On a mixed fleet a GPU workload gets a claim priced only against GPU nodes,
// and a TPU workload gets no claim: its pod selects the smallest TPU node
// shape that holds it.
func TestMixedFleetPlacesEachTypeOnItsOwnNodes(t *testing.T) {
	objects := append(enabledNode(), tpuNode("tpu-a", "tpu-v6e-slice")...)
	objects = append(objects, tpuNode("tpu-b", "tpu-v5-lite-podslice")...)
	objects = append(objects, worker("g", "model-a", openrlv1alpha1.RoleTrainer, "12Gi"), tpuWorker("t", "model-b"))
	r := newReconciler(t, objects...)
	settle(t, r, "g", "t")

	var tiers []string
	for _, sub := range claimFor(t, r, "g").Spec.Devices.Requests[0].FirstAvailable {
		tiers = append(tiers, sub.Name)
	}
	if strings.Join(tiers, ",") != "t1x96" {
		t.Errorf("GPU tiers = %v, want t1x96", tiers)
	}
	// 24Gi does not fit a 16Gi v5e chip.
	if got := getPod(t, r, "orw-t").Spec.NodeSelector[NodeLabelTPUAccelerator]; got != "tpu-v6e-slice" {
		t.Errorf("t selects accelerator %q, want tpu-v6e-slice", got)
	}
	if claim := getWorker(t, r, "t").Status.ClaimName; claim != "" {
		t.Errorf("TPU worker has claim %s", claim)
	}

	// A 12Gi TPU worker fits both chip sizes and takes the smaller.
	small := tpuWorker("t-small", "model-c")
	small.Spec.Accelerator.Memory = resource.MustParse("12Gi")
	if err := r.Create(context.Background(), small); err != nil {
		t.Fatal(err)
	}
	settle(t, r, "t-small")
	if got := getPod(t, r, "orw-t-small").Spec.NodeSelector[NodeLabelTPUAccelerator]; got != "tpu-v5-lite-podslice" {
		t.Errorf("t-small selects accelerator %q, want tpu-v5-lite-podslice", got)
	}
}

// readFleet tags every node with its type and counts each type apart. TPU
// chips are counted from the node's allocatable and sized from the memory
// table; chips of an accelerator the table lacks still count, but size
// nothing.
func TestFleetCountsCapacityPerType(t *testing.T) {
	objects := append(enabledNode(), tpuNode("tpu-a", "tpu-v6e-slice")...)
	objects = append(objects, tpuNode("tpu-b", "tpu-v4")...)
	r := newReconciler(t, append(objects, tpuWorker("t", "model-b"))...)

	fleet, err := r.readFleet(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if nodes, devices := fleet.Capacity("GPU"); nodes != 1 || devices != 2 {
		t.Errorf("GPU capacity = %d nodes, %d devices; want 1, 2", nodes, devices)
	}
	if nodes, devices := fleet.Capacity("TPU"); nodes != 2 || devices != 8 {
		t.Errorf("TPU capacity = %d nodes, %d devices; want 2, 8", nodes, devices)
	}
	if got := fleet.Nodes[testNode].Type; got != "GPU" {
		t.Errorf("%s type = %q, want GPU", testNode, got)
	}
	if got := fleet.Nodes["tpu-a"].DeviceMemoryBytes; got != 32*placement.GiB {
		t.Errorf("tpu-a device memory = %d, want 32Gi from the table", got)
	}
	if got := fleet.Nodes["tpu-b"].DeviceMemoryBytes; got != 0 {
		t.Errorf("tpu-b device memory = %d, want 0: tpu-v4 is not in the table", got)
	}

	runReconcile(t, r, "t")
	if pod := getPod(t, r, "orw-t"); pod == nil || pod.Spec.NodeSelector[NodeLabelTPUAccelerator] != "tpu-v6e-slice" {
		t.Errorf("pod = %+v, want one on the table-sized chips", pod)
	}
}

// With no node of its type a workload waits like any other unplaced worker,
// and its reason names the missing type.
func TestNoNodeOfTheTypeWaitsNamingTheType(t *testing.T) {
	for _, tc := range []struct {
		name    string
		fleet   []client.Object
		worker  *openrlv1alpha1.Workload
		mention string
	}{
		{"TPU on GPU-only", enabledNode(), tpuWorker("w", "model-a"), "no enabled node has TPU devices"},
		{"GPU on TPU-only", tpuNode("tpu-a", "tpu-v6e-slice"), trainerWorker("w", "model-a"), "no enabled node has GPU devices"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newReconciler(t, append(tc.fleet, tc.worker)...)
			if result := runReconcile(t, r, "w"); result.RequeueAfter == 0 {
				t.Errorf("requeueAfter = 0, want a retry")
			}
			after := getWorker(t, r, "w")
			if after.Status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(after.Status.Reason, tc.mention) {
				t.Fatalf("status = %+v, want Pending with %q", after.Status, tc.mention)
			}
			if after.Status.ClaimName != "" {
				t.Errorf("a claim was cut: %s", after.Status.ClaimName)
			}
		})
	}
}

// A TPU worker's pod requests every chip of its node shape and selects that
// shape by the accelerator and topology labels, which is what GKE admits. It
// has no claim, no ledger seat and no time-slice group, and teardown still
// releases the workload.
func TestTPUWorkerRequestsTheWholeNode(t *testing.T) {
	r := newReconciler(t, append(tpuNode("tpu-a", "tpu-v6e-slice"), tpuWorker("t", "model-a"))...)

	runReconcile(t, r, "t")
	pod := getPod(t, r, "orw-t")
	if pod == nil {
		t.Fatal("no pod after one reconcile")
	}
	if got := tpuChips(t, pod); got != 4 {
		t.Errorf("pod requests %d chips, want the node's 4", got)
	}
	wantSelector := map[string]string{NodeLabelTPUAccelerator: "tpu-v6e-slice", NodeLabelTPUTopology: "2x2"}
	if !maps.Equal(pod.Spec.NodeSelector, wantSelector) {
		t.Errorf("node selector = %v, want %v", pod.Spec.NodeSelector, wantSelector)
	}
	if !requiresNodeLabels(pod, NodeLabelEnabled, NodeLabelTrainer) {
		t.Errorf("pod does not require an enabled trainer node")
	}
	container := pod.Spec.Containers[0]
	if len(pod.Spec.ResourceClaims) != 0 || len(container.Resources.Claims) != 0 {
		t.Errorf("pod references claims: %+v", pod.Spec.ResourceClaims)
	}
	if envOf(container, timeSliceGroupEnv) != "" || envOf(container, "KEEP_ME") != "1" {
		t.Errorf("env = %+v, want the template's and no time-slice group", container.Env)
	}
	var claims resourcev1.ResourceClaimList
	if err := r.List(context.Background(), &claims); err != nil || len(claims.Items) != 0 {
		t.Errorf("claims = %d (err %v), want none", len(claims.Items), err)
	}
	var ledgers openrlv1alpha1.ClaimLedgerList
	if err := r.List(context.Background(), &ledgers); err != nil || len(ledgers.Items) != 0 {
		t.Errorf("ledgers = %d (err %v), want none", len(ledgers.Items), err)
	}

	pod.Spec.NodeName = "tpu-a"
	if err := r.Update(context.Background(), pod); err != nil {
		t.Fatal(err)
	}
	pod.Status.Phase = corev1.PodRunning
	if err := r.Status().Update(context.Background(), pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, "t")
	running := getWorker(t, r, "t").Status
	if running.Phase != openrlv1alpha1.PhaseRunning || running.NodeName != "tpu-a" || running.ClaimName != "" {
		t.Fatalf("status = %+v, want Running on tpu-a with no claim", running)
	}

	if err := r.Delete(context.Background(), getWorker(t, r, "t")); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, "t") // deletes the pod
	runReconcile(t, r, "t") // pod gone: finalizer removed
	var gone openrlv1alpha1.Workload
	if err := r.Get(context.Background(), types.NamespacedName{Namespace: testNamespace, Name: "t"}, &gone); !apierrors.IsNotFound(err) {
		t.Fatalf("worker still present after teardown: %v", err)
	}
}

// The chip count and the selector are the chosen node's own, whatever its
// shape: a one-chip v7x node (2x96Gi TensorCores) is requested as one chip.
func TestTPUWorkerRequestMatchesTheNodeShape(t *testing.T) {
	objects := append(tpuNode("tpu-a", "tpu-v6e-slice"), tpuNodeOf("tpu-b", "tpu7x", "1x1x1", 1)...)
	big := tpuWorker("t", "model-a")
	big.Spec.Accelerator.Memory = resource.MustParse("64Gi")
	r := newReconciler(t, append(objects, big)...)

	runReconcile(t, r, "t")
	pod := getPod(t, r, "orw-t")
	if pod == nil {
		t.Fatal("no pod after one reconcile")
	}
	wantSelector := map[string]string{NodeLabelTPUAccelerator: "tpu7x", NodeLabelTPUTopology: "1x1x1"}
	if got := tpuChips(t, pod); got != 1 || !maps.Equal(pod.Spec.NodeSelector, wantSelector) {
		t.Errorf("pod requests %d chips on %v, want 1 on %v", got, pod.Spec.NodeSelector, wantSelector)
	}
}

// A TPU worker too big for every chip gets no pod and a reason naming what
// the fleet offers; one kube-scheduler cannot place yet waits as Pending.
func TestTPUWorkerWaitsWithoutAFreeOrFittingNode(t *testing.T) {
	huge := tpuWorker("huge", "model-a")
	huge.Spec.Accelerator.Memory = resource.MustParse("64Gi")
	r := newReconciler(t, append(tpuNode("tpu-a", "tpu-v6e-slice"), huge, tpuWorker("t", "model-b"))...)

	if result := runReconcile(t, r, "huge"); result.RequeueAfter == 0 {
		t.Errorf("requeueAfter = 0, want a retry")
	}
	if status := getWorker(t, r, "huge").Status; status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(status.Reason, "32Gi x 4") {
		t.Errorf("status = %+v, want Pending naming the 32Gi x 4 pool", status)
	}
	if pod := getPod(t, r, "orw-huge"); pod != nil {
		t.Errorf("a pod was created for a worker no node holds")
	}

	runReconcile(t, r, "t")
	markUnschedulable(t, r, "t", time.Now())
	if result := runReconcile(t, r, "t"); result.RequeueAfter == 0 {
		t.Errorf("requeueAfter = 0, want a retry")
	}
	if status := getWorker(t, r, "t").Status; status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(status.Reason, "Unschedulable") {
		t.Errorf("status = %+v, want Pending and Unschedulable", status)
	}
}

// A TPU node whose available host memory cannot hold the worker's pod request
// is skipped even if its chips are smaller, so a larger-host shape is chosen
// instead of creating an unschedulable pod. Foreign pods count against the
// node's host memory, while a busy OpenRL TPU worker pod on that node does not
// disqualify the shape from queueing in kube-scheduler.
func TestTPUShapeChecksHostMemoryFitAndPreservesQueueing(t *testing.T) {
	v5e := tpuNodeOf("tpu-v5e", "tpu-v5-lite-podslice", "2x2", 4)[0].(*corev1.Node)
	v5e.Status.Allocatable[corev1.ResourceMemory] = resource.MustParse("64Gi")
	v6e := tpuNodeOf("tpu-v6e", "tpu-v6e-slice", "2x2", 4)[0].(*corev1.Node)
	v6e.Status.Allocatable[corev1.ResourceMemory] = resource.MustParse("256Gi")

	// 12Gi accelerator fits v5e (16Gi), but 128Gi host memory fits only v6e.
	bigHost := tpuWorker("big-host", "model-a")
	bigHost.Spec.Accelerator.Memory = resource.MustParse("12Gi")
	bigHost.Spec.Template.Spec.Containers[0].Resources.Requests = corev1.ResourceList{
		corev1.ResourceMemory: resource.MustParse("128Gi"),
	}

	// Foreign system pod consuming 20Gi leaves 44Gi on v5e.
	daemon := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "kube-daemon", Namespace: "kube-system"},
		Spec: corev1.PodSpec{
			NodeName: "tpu-v5e",
			Containers: []corev1.Container{{
				Name:      "agent",
				Resources: corev1.ResourceRequirements{Requests: corev1.ResourceList{corev1.ResourceMemory: resource.MustParse("20Gi")}},
			}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	}

	// Busy managed TPU worker pod holding 40Gi on v5e must NOT prevent a second
	// 40Gi worker from selecting v5e and queueing in kube-scheduler.
	busyWorkerPod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "orw-existing",
			Namespace: testNamespace,
			Labels:    map[string]string{LabelWorker: "existing", LabelRole: string(openrlv1alpha1.RoleTrainer)},
		},
		Spec: corev1.PodSpec{
			NodeName: "tpu-v5e",
			Containers: []corev1.Container{{
				Name:      "worker",
				Resources: corev1.ResourceRequirements{Requests: corev1.ResourceList{corev1.ResourceMemory: resource.MustParse("40Gi")}},
			}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	}

	queued := tpuWorker("queued", "model-b")
	queued.Spec.Accelerator.Memory = resource.MustParse("12Gi")
	queued.Spec.Template.Spec.Containers[0].Resources.Requests = corev1.ResourceList{
		corev1.ResourceMemory: resource.MustParse("40Gi"),
	}

	// 50Gi exceeds v5e's 44Gi after the 20Gi daemon, so it must pick v6e.
	overDaemon := tpuWorker("over-daemon", "model-c")
	overDaemon.Spec.Accelerator.Memory = resource.MustParse("12Gi")
	overDaemon.Spec.Template.Spec.Containers[0].Resources.Requests = corev1.ResourceList{
		corev1.ResourceMemory: resource.MustParse("50Gi"),
	}

	// 300Gi fits neither node's host memory and stays Pending without a pod.
	tooBigHost := tpuWorker("too-big-host", "model-d")
	tooBigHost.Spec.Accelerator.Memory = resource.MustParse("12Gi")
	tooBigHost.Spec.Template.Spec.Containers[0].Resources.Requests = corev1.ResourceList{
		corev1.ResourceMemory: resource.MustParse("300Gi"),
	}

	r := newReconciler(t, v5e, v6e, daemon, busyWorkerPod, bigHost, queued, overDaemon, tooBigHost)
	for _, name := range []string{"big-host", "queued", "over-daemon", "too-big-host"} {
		runReconcile(t, r, name)
	}

	if got := getPod(t, r, "orw-big-host").Spec.NodeSelector[NodeLabelTPUAccelerator]; got != "tpu-v6e-slice" {
		t.Errorf("big-host selects %q, want tpu-v6e-slice", got)
	}
	if got := getPod(t, r, "orw-queued").Spec.NodeSelector[NodeLabelTPUAccelerator]; got != "tpu-v5-lite-podslice" {
		t.Errorf("queued selects %q, want tpu-v5-lite-podslice (must still queue while TPU is busy)", got)
	}
	if got := getPod(t, r, "orw-over-daemon").Spec.NodeSelector[NodeLabelTPUAccelerator]; got != "tpu-v6e-slice" {
		t.Errorf("over-daemon selects %q, want tpu-v6e-slice", got)
	}
	if pod := getPod(t, r, "orw-too-big-host"); pod != nil {
		t.Errorf("too-big-host created a pod when no TPU node fits its host memory")
	}
	if status := getWorker(t, r, "too-big-host").Status; status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(status.Reason, "host memory") {
		t.Errorf("too-big-host status = %+v, want Pending mentioning host memory", status)
	}
}

// A multi-chip TPU workload requires a node with the exact requested chip
// count (whole-node allocation) and enough per-chip memory. When only wider
// nodes exist (e.g. 8-chip nodes for a 4-chip request), it stays Pending with
// a NoCapacity reason instead of claiming the wider node and failing at launch.
func TestMultiChipTPUWorkerRequiresExactChipCount(t *testing.T) {
	multiWorker := func(name string, devices int32, mem string) *openrlv1alpha1.Workload {
		w := tpuWorker(name, "model-mc")
		w.Spec.Accelerator.Mode = openrlv1alpha1.AcceleratorModeMultiDevice
		w.Spec.Accelerator.Devices = devices
		w.Spec.Accelerator.Memory = resource.MustParse(mem)
		return w
	}

	// Fleet with only an 8-chip node must refuse a 4-chip request.
	r8 := newReconciler(t, append(tpuNodeOf("tpu-8", "tpu-v6e-slice", "2x4", 8), multiWorker("mc4", 4, "24Gi"))...)
	if result := runReconcile(t, r8, "mc4"); result.RequeueAfter == 0 {
		t.Errorf("requeueAfter = 0, want retry while waiting for exact 4-chip shape")
	}
	if pod := getPod(t, r8, "orw-mc4"); pod != nil {
		t.Errorf("mc4 created a pod on an 8-chip node: %+v", pod.Spec.NodeSelector)
	}
	if status := getWorker(t, r8, "mc4").Status; status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(status.Reason, "NoCapacity") || !strings.Contains(status.Reason, "exactly 4 device(s)") || !strings.Contains(status.Reason, "32Gi x 8 tpu-v6e-slice") {
		t.Errorf("mc4 status = %+v, want Pending with NoCapacity mentioning exactly 4 device(s) and 32Gi x 8 tpu-v6e-slice", status)
	}

	// Fleet with both 4-chip and 8-chip nodes places 4-chip on 4-chip and 8-chip on 8-chip.
	fleet := append(tpuNodeOf("tpu-v5e-4", "tpu-v5-lite-podslice", "2x2", 4), tpuNodeOf("tpu-v6e-4", "tpu-v6e-slice", "2x2", 4)...)
	fleet = append(fleet, tpuNodeOf("tpu-v6e-8", "tpu-v6e-slice", "2x4", 8)...)
	r := newReconciler(t, append(fleet, multiWorker("mc4-ok", 4, "24Gi"), multiWorker("mc8-ok", 8, "24Gi"))...)
	runReconcile(t, r, "mc4-ok")
	runReconcile(t, r, "mc8-ok")

	pod4 := getPod(t, r, "orw-mc4-ok")
	if pod4 == nil {
		t.Fatal("mc4-ok did not create a pod")
	}
	if got := tpuChips(t, pod4); got != 4 {
		t.Errorf("mc4-ok requests %d chips, want 4", got)
	}
	// 24Gi per chip skips 16Gi v5e-4 and selects 32Gi v6e-4.
	if got := pod4.Spec.NodeSelector[NodeLabelTPUAccelerator]; got != "tpu-v6e-slice" {
		t.Errorf("mc4-ok selects %q, want tpu-v6e-slice", got)
	}
	if got := pod4.Spec.NodeSelector[NodeLabelTPUTopology]; got != "2x2" {
		t.Errorf("mc4-ok topology = %q, want 2x2", got)
	}

	pod8 := getPod(t, r, "orw-mc8-ok")
	if pod8 == nil {
		t.Fatal("mc8-ok did not create a pod")
	}
	if got := tpuChips(t, pod8); got != 8 {
		t.Errorf("mc8-ok requests %d chips, want 8", got)
	}
	if got := pod8.Spec.NodeSelector[NodeLabelTPUTopology]; got != "2x4" {
		t.Errorf("mc8-ok topology = %q, want 2x4", got)
	}
}

// A multi-host TPU slice node (e.g. a 2-host 2x4 slice where each node has 4
// allocatable chips) is skipped by single-pod placement so a 4-chip pod never
// lands on half of a multi-host slice.
func TestMultiHostTPUNodeSkippedForSinglePodPlacement(t *testing.T) {
	multiWorker := func(name string, devices int32, mem string) *openrlv1alpha1.Workload {
		w := tpuWorker(name, "model-mh")
		w.Spec.Accelerator.Mode = openrlv1alpha1.AcceleratorModeMultiDevice
		w.Spec.Accelerator.Devices = devices
		w.Spec.Accelerator.Memory = resource.MustParse(mem)
		return w
	}

	// Only a 2-host 2x4 slice (4 allocatable chips on this host): ignored.
	rOnly := newReconciler(t, append(tpuNodeOf("tpu-mh", "tpu-v6e-slice", "2x4", 4), multiWorker("mc4", 4, "24Gi"), tpuWorker("s1", "model-s1"))...)
	runReconcile(t, rOnly, "mc4")
	runReconcile(t, rOnly, "s1")
	if pod := getPod(t, rOnly, "orw-mc4"); pod != nil {
		t.Errorf("mc4 created a pod on a multi-host TPU slice node: %+v", pod.Spec.NodeSelector)
	}
	if pod := getPod(t, rOnly, "orw-s1"); pod != nil {
		t.Errorf("s1 created a pod on a multi-host TPU slice node: %+v", pod.Spec.NodeSelector)
	}
	if status := getWorker(t, rOnly, "mc4").Status; status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(status.Reason, "no enabled node has TPU devices") {
		t.Errorf("mc4 status = %+v, want Pending with no enabled TPU node", status)
	}

	// With both a multi-host 2x4 (4 chips/host) and a single-host 2x2 (4 chips),
	// a 4-chip workload places on the single-host 2x2 shape.
	mixed := append(tpuNodeOf("tpu-mh", "tpu-v6e-slice", "2x4", 4), tpuNodeOf("tpu-sh", "tpu-v6e-slice", "2x2", 4)...)
	rMixed := newReconciler(t, append(mixed, multiWorker("mc4-sh", 4, "24Gi"))...)
	runReconcile(t, rMixed, "mc4-sh")
	pod := getPod(t, rMixed, "orw-mc4-sh")
	if pod == nil {
		t.Fatal("mc4-sh did not create a pod on the single-host 2x2 node")
	}
	if got := pod.Spec.NodeSelector[NodeLabelTPUTopology]; got != "2x2" {
		t.Errorf("mc4-sh topology = %q, want 2x2", got)
	}
}

func TestTPUTopologyChips(t *testing.T) {
	for _, tc := range []struct {
		topology string
		want     int
		ok       bool
	}{
		{"1x1", 1, true},
		{"2x2", 4, true},
		{"2x4", 8, true},
		{"2x2x1", 4, true},
		{"2x2x2", 8, true},
		{"4x4x4", 64, true},
		{"", 0, false},
		{"4", 0, false},
		{"2x0", 0, false},
		{"2x-2", 0, false},
		{"bad", 0, false},
	} {
		got, ok := tpuTopologyChips(tc.topology)
		if got != tc.want || ok != tc.ok {
			t.Errorf("tpuTopologyChips(%q) = (%d, %v), want (%d, %v)", tc.topology, got, ok, tc.want, tc.ok)
		}
	}
}

// Dual-core TPU v7x nodes expose two logical 96Gi TensorCores per physical
// chip:
//   - a 4-chip 2x2x1 node matches Devices=8 and requests 4 physical chips;
//     Devices=4 does not match.
//   - a 1-chip 1x1x1 node matches Devices=2 (and single-device <= 96Gi) and
//     requests 1 physical chip; single-device > 96Gi stays Pending.
//   - a multi-host 2x2x2 slice on 4-chip hosts is still skipped based on
//     physical chip count.
func TestTPU7xDualCoreScheduling(t *testing.T) {
	multiWorker := func(name string, devices int32, mem string) *openrlv1alpha1.Workload {
		w := tpuWorker(name, "model-v7x")
		w.Spec.Accelerator.Mode = openrlv1alpha1.AcceleratorModeMultiDevice
		w.Spec.Accelerator.Devices = devices
		w.Spec.Accelerator.Memory = resource.MustParse(mem)
		return w
	}

	// 4-chip single-host (8 TensorCores) + multi-host 2x2x2 (skipped)
	nodes := append(
		tpuNodeOf("tpu-v7x-4t", "tpu7x", "2x2x1", 4),
		tpuNodeOf("tpu-v7x-mh", "tpu7x", "2x2x2", 4)...,
	)
	r := newReconciler(t, append(nodes, multiWorker("mc8", 8, "35Gi"), multiWorker("mc4", 4, "35Gi"))...)
	runReconcile(t, r, "mc8")
	runReconcile(t, r, "mc4")

	pod8 := getPod(t, r, "orw-mc8")
	if pod8 == nil {
		t.Fatal("mc8 did not create a pod on the 4-chip (8-TensorCore) tpu7x node")
	}
	want4t := map[string]string{NodeLabelTPUAccelerator: "tpu7x", NodeLabelTPUTopology: "2x2x1"}
	if got := tpuChips(t, pod8); got != 4 || !maps.Equal(pod8.Spec.NodeSelector, want4t) {
		t.Errorf("mc8 pod requests %d chips on %v, want 4 on %v", got, pod8.Spec.NodeSelector, want4t)
	}
	if pod4 := getPod(t, r, "orw-mc4"); pod4 != nil {
		t.Errorf("mc4 unexpectedly created a pod on an 8-TensorCore tpu7x node: %+v", pod4.Spec.NodeSelector)
	}
	if status := getWorker(t, r, "mc4").Status; status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(status.Reason, "96Gi x 8") {
		t.Errorf("mc4 status = %+v, want Pending naming 96Gi x 8 tpu7x pool", status)
	}

	// 1-chip single-host (2 TensorCores): Devices=2 fits (requests 1 chip),
	// while a single-device worker asking for 100Gi (> 96Gi per core) waits.
	tooBig := tpuWorker("single-100gi", "model-v7x")
	tooBig.Spec.Accelerator.Memory = resource.MustParse("100Gi")
	r1 := newReconciler(t, append(tpuNodeOf("tpu-v7x-1t", "tpu7x", "1x1x1", 1), multiWorker("mc2", 2, "64Gi"), tooBig)...)
	runReconcile(t, r1, "mc2")
	runReconcile(t, r1, "single-100gi")

	pod2 := getPod(t, r1, "orw-mc2")
	if pod2 == nil {
		t.Fatal("mc2 did not create a pod on the 1-chip (2-TensorCore) tpu7x node")
	}
	want1t := map[string]string{NodeLabelTPUAccelerator: "tpu7x", NodeLabelTPUTopology: "1x1x1"}
	if got := tpuChips(t, pod2); got != 1 || !maps.Equal(pod2.Spec.NodeSelector, want1t) {
		t.Errorf("mc2 pod requests %d chips on %v, want 1 on %v", got, pod2.Spec.NodeSelector, want1t)
	}
	if podBig := getPod(t, r1, "orw-single-100gi"); podBig != nil {
		t.Errorf("single-100gi unexpectedly created a pod on a 96Gi/core tpu7x node: %+v", podBig.Spec.NodeSelector)
	}
	if status := getWorker(t, r1, "single-100gi").Status; status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(status.Reason, "96Gi x 2") {
		t.Errorf("single-100gi status = %+v, want Pending naming 96Gi x 2 tpu7x pool", status)
	}
}

// Whole-node TPU pods without an explicit memory limit get their container
// memory limit derived from the chosen TPU shape's available host memory
// (allocatable minus foreign pods), while explicit template limits and nodes
// without reported allocatable memory are respected.
func TestTPUWorkerMemoryLimitDerivedFromNodeShape(t *testing.T) {
	foreignPod := func(name, nodeName, mem string) *corev1.Pod {
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "kube-system"},
			Spec: corev1.PodSpec{
				NodeName: nodeName,
				Containers: []corev1.Container{{
					Name: "agent",
					Resources: corev1.ResourceRequirements{
						Requests: corev1.ResourceList{corev1.ResourceMemory: resource.MustParse(mem)},
					},
				}},
			},
			Status: corev1.PodStatus{Phase: corev1.PodRunning},
		}
	}

	// Two identical 700Gi TPU nodes: tpu-a has 100Gi reserved by a foreign pod,
	// tpu-b has 10Gi reserved. tpuShape should prefer tpu-b (690Gi available)
	// and derive a 690Gi memory limit while preserving the 40Gi request.
	w := tpuWorker("t-auto", "model-a")
	w.Spec.Template.Spec.Containers[0].Resources.Requests = corev1.ResourceList{
		corev1.ResourceMemory: resource.MustParse("40Gi"),
	}
	objs := append(tpuNode("tpu-a", "tpu-v6e-slice"), tpuNode("tpu-b", "tpu-v6e-slice")...)
	objs = append(objs, foreignPod("sys-a", "tpu-a", "100Gi"), foreignPod("sys-b", "tpu-b", "10Gi"), w)
	r := newReconciler(t, objs...)
	runReconcile(t, r, "t-auto")

	pod := getPod(t, r, "orw-t-auto")
	if pod == nil {
		t.Fatal("t-auto did not create a pod")
	}
	res := pod.Spec.Containers[0].Resources
	wantReq := resource.MustParse("40Gi")
	wantLim := resource.MustParse("690Gi")
	if !res.Requests[corev1.ResourceMemory].Equal(wantReq) {
		t.Errorf("memory request = %s, want %s", res.Requests.Memory().String(), wantReq.String())
	}
	if !res.Limits[corev1.ResourceMemory].Equal(wantLim) {
		t.Errorf("memory limit = %s, want %s", res.Limits.Memory().String(), wantLim.String())
	}

	// An explicit memory limit on the Workload template is preserved untouched.
	wExplicit := tpuWorker("t-explicit", "model-b")
	wExplicit.Spec.Template.Spec.Containers[0].Resources = corev1.ResourceRequirements{
		Requests: corev1.ResourceList{corev1.ResourceMemory: resource.MustParse("40Gi")},
		Limits:   corev1.ResourceList{corev1.ResourceMemory: resource.MustParse("128Gi")},
	}
	if err := r.Create(context.Background(), wExplicit); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, "t-explicit")
	podExplicit := getPod(t, r, "orw-t-explicit")
	if podExplicit == nil {
		t.Fatal("t-explicit did not create a pod")
	}
	wantExplicit := resource.MustParse("128Gi")
	if got := podExplicit.Spec.Containers[0].Resources.Limits[corev1.ResourceMemory]; !got.Equal(wantExplicit) {
		t.Errorf("explicit memory limit = %s, want %s", got.String(), wantExplicit.String())
	}

	// A node reporting no allocatable memory leaves memory limits unset.
	noMemNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: "tpu-nomem", Labels: map[string]string{
			NodeLabelEnabled:        "true",
			NodeLabelTPUAccelerator: "tpu-v6e-slice",
			NodeLabelTPUTopology:    "2x2",
		}},
		Status: corev1.NodeStatus{Allocatable: corev1.ResourceList{
			TPUResource: *resource.NewQuantity(4, resource.DecimalSI),
		}},
	}
	wNoMem := tpuWorker("t-nomem", "model-c")
	wNoMem.Spec.Template.Spec.Containers[0].Resources.Requests = corev1.ResourceList{
		corev1.ResourceMemory: resource.MustParse("40Gi"),
	}
	rNoMem := newReconciler(t, noMemNode, wNoMem)
	runReconcile(t, rNoMem, "t-nomem")
	podNoMem := getPod(t, rNoMem, "orw-t-nomem")
	if podNoMem == nil {
		t.Fatal("t-nomem did not create a pod")
	}
	if _, hasLimit := podNoMem.Spec.Containers[0].Resources.Limits[corev1.ResourceMemory]; hasLimit {
		t.Errorf("memory limit set on node without allocatable memory: %s", podNoMem.Spec.Containers[0].Resources.Limits.Memory().String())
	}
}

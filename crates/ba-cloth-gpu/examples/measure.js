// Post-bake check for studio.js. Keep geometry measurement out of the
// timing bracket. The fixture has identity world transforms on Flare.
const cloth = D.objects.Flare;
const edges = new Int32Array(cloth.data.edges.length * 2);
cloth.data.edges.foreach_get("vertices", edges);
const samples = new Float32Array(3 * cloth.data.vertices.length * 190);
let minimumGap = Infinity, intersections = 0, peak = 0, maxPinError = 0;
const length = (p, a, b) => Math.hypot(
    p[3*a] - p[3*b], p[3*a+1] - p[3*b+1], p[3*a+2] - p[3*b+2]
);
const frame = C.scene.frame_current;
try {
    for (let f = 1; f <= 190; ++f) {
        C.scene.frame_set(f);
        const p = bulk.mesh_read({object: "Flare"}).positions;
        samples.set(p, (f-1) * p.length);
        for (let i = 0; i < 3*128; i++) {
            maxPinError = Math.max(maxPinError, Math.abs(p[i] - samples[i]));
        }
        for (let i = 0; i < edges.length; i += 2) {
            const a = edges[i], b = edges[i + 1];
            peak = Math.max(peak, length(p, a, b) / length(samples, a, b) - 1);
        }
        const gap = await ba.spatial.clearance({a: "Flare", b: "Form"});
        minimumGap = Math.min(minimumGap, gap.signed_distance_mm);
        if (gap.signed_distance_mm <= 0) ++intersections;
    }
} finally {
    C.scene.frame_set(frame);
}
if (params.prefix) {
    const chunk = samples.length / 5;
    for (let i = 0; i < 5; ++i) {
        fs.write_bytes(params.prefix + i, samples.slice(i * chunk, (i + 1) * chunk));
    }
}
return {minimumGap, intersections, maxPinError, maxExtensionPercent: 100 * peak};

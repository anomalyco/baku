// Compatibility path for hosts without the standalone worker. Only ever
// edit copies: a bake target must not replace the user's active shader.
const obj = D.objects.get(params.object);
if (!obj || obj.type !== "MESH") throw new Error("Expected a mesh bake target");
const sc = C.scene, original = obj.data, active = C.view_layer.objects.active;
const resolution = params.resolution ?? 1024;
const width = params.width ?? resolution, height = params.height ?? resolution;
const type = params.type ?? "COMBINED";
const engine = sc.render.engine, samples = sc.cycles.samples, device = sc.cycles.device;
const mesh = original.copy(), materials = [];
const image = D.images.new("Lightmap", width, height, {alpha:true, float_buffer:true});
try {
    obj.data = mesh;
    const requested = params.uv_map ?? params.uv_layer;
    let uv;
    if (requested !== undefined && requested !== null) {
        uv = mesh.uv_layers.get(requested);
        if (!uv) throw new Error("UV map '" + requested + "' not found on the bake target");
        if (params.uv || params.unwrap) throw new Error("Conflicting UV sources");
    } else {
        uv = mesh.uv_layers.active;
        if (params.uv && (uv || params.unwrap)) throw new Error("Conflicting UV sources");
        if (!uv) {
            if (!params.uv && !params.unwrap) throw new Error("Missing UVs: use --unwrap true");
            if (Array.from(mesh.polygons).some(face=>face.loop_total!==3))
                throw new Error("Generated UVs require a triangulated mesh");
            uv = mesh.uv_layers.new({name:"UVMap"});
            const data = mesh.uv_layers.active.data, n = Math.ceil(Math.sqrt(data.length / 3));
            if (params.uv && params.uv.length!==data.length) throw new Error("Expected a UV pair per corner");
            for (let i=0;i<data.length/3;i++) {
                const x=i%n, y=Math.floor(i/n);
                data[i*3].uv = params.uv?.[i*3] ?? [x/n,y/n];
                data[i*3+1].uv = params.uv?.[i*3+1] ?? [(x+1)/n,y/n];
                data[i*3+2].uv = params.uv?.[i*3+2] ?? [(x+.5)/n,(y+1)/n];
            }
        }
    }
    const slots=Array.from(mesh.materials);
    mesh.materials.clear();
    if(!slots.length) slots.push(null);
    for (const slot of slots) {
        const mat=slot ? slot.copy() : D.materials.new("Lightmap");
        materials.push(mat);
        mat.use_nodes=true;
        mesh.materials.append(mat);
        const tree=mat.node_tree, node=tree.nodes.new("ShaderNodeTexImage");
        node.image=image;
        tree.nodes.active=node;
    }
    sc.render.engine="CYCLES";
    sc.cycles.samples=params.samples ?? 16;
    const requestedDevice = (params.device ?? "AUTO").toUpperCase();
    sc.cycles.device = requestedDevice === "CPU" ? "CPU" : "GPU";
    C.view_layer.objects.active=obj;
    const bakeArgs = {
        type, margin: params.margin ?? 0, use_clear: params.use_clear ?? true,
        uv_layer: uv.name, normal_space: params.normal_space ?? "OBJECT",
        width, height, device: requestedDevice
    };
    if (params.pass_filter !== undefined) {
        bakeArgs.pass_filter = params.pass_filter;
    } else if (
        params.pass_direct !== undefined ||
        params.pass_indirect !== undefined ||
        params.pass_color !== undefined
    ) {
        const pf = [];
        if (params.pass_direct ?? true) pf.push("DIRECT");
        if (params.pass_indirect ?? true) pf.push("INDIRECT");
        if (params.pass_color ?? true) pf.push("COLOR");
        bakeArgs.pass_filter = pf;
    }
    if (params.samples !== undefined) bakeArgs.samples = params.samples;
    const status=await bpy.ops.object.bake(bakeArgs,
        {active_object:obj.name, selected_objects:[obj.name]});
    if(!String(status).includes("FINISHED")) throw new Error("Bake did not finish");
    return await ba.image.save({image:image.name,path:params.path,raw:true,
        bit_depth:params.path.toLowerCase().endsWith(".exr") ? 32 : 16});
} finally {
    sc.render.engine=engine;
    sc.cycles.samples=samples;
    sc.cycles.device=device;
    C.view_layer.objects.active=active;
    obj.data=original;
    D.meshes.remove(mesh);
    for(const mat of materials) D.materials.remove(mat);
    D.images.remove(image);
}

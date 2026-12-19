// Missing names are trapped at access time, including computed keys. The
// host latches the first unsupported operation even if user code catches it.
const {ba,bpy,D,C} = (() => {
    const call = __call;
    const closed = (path, fields, read, write) => {
        const unsupported = key => call("unsupported", {path: path + "." + key});
        return __items(fields, read || unsupported, write || unsupported, unsupported);
    };
    const group = (path, fields) => closed(path, Object.freeze(fields));
    const command = name => (options = {}) => call(name, options);
    const active = () => object(call("object.active",{}));
    const object = name => {
        if (!name || !call("object.get", {object:name})) return null;
        const get = () => call("object.get", {object:name});
        const set = fields => {
            name = call("object.transform", {object:name,...fields}).object;
        };
        const materials = group("bpy.data.materials", {
            append: m => set({material:m.name}),
            clear: () => set({material:null}),
        });
        const data = closed("bpy.context.object.data", {materials},
            key => call("data.get",{object:name,key}),
            (key,value) => call("data.set",{object:name,key,value}));
        const vector = key => {
            const v = {length:3, toJSON:() => get().transform[key], [Symbol.iterator]() {return get().transform[key][Symbol.iterator]();}};
            for (let i=0; i<3; ++i) {
                Object.defineProperty(v,i,{
                    enumerable:true,
                    get: () => get().transform[key][i],
                    set: x => { const a=get().transform[key]; a[i]=x; set({[key]:a}); },
                });
            }
            for (const [i,axis] of ["x","y","z"].entries()) {
                Object.defineProperty(v,axis,{get:()=>v[i],set:x=>{v[i]=x;}});
            }
            return closed("bpy.context.object."+key,v);
        };
        return closed("bpy.context.object", {
            get name(){return name;},
            set name(v){set({name:v});},
            get data(){return data;},
            get location(){return vector("location");},
            set location(v){set({location:Array.from(v)});},
            get rotation_euler(){return vector("rotation");},
            set rotation_euler(v){set({rotation:Array.from(v)});},
            get scale(){return vector("scale");},
            set scale(v){set({scale:Array.from(v)});},
        });
    };
    const add = name => (options = {}, ...extra) => {
        if (extra.length) return call("unsupported",{path:name+" context override"});
        return call(name,options);
    };
    const mesh = {
        boolean:add("mesh.boolean"),
        inspect:command("mesh.inspect"),
        from_buffers:options => {
            const p={...options};
            for(const k of ["positions","indices"]) if(ArrayBuffer.isView(p[k])) p[k]=Array.from(p[k]);
            return add("mesh.from_buffers")(p);
        }
    };
    const ops = {};
    for (const shape of ["cube","uv_sphere","cylinder","plane","torus"]) {
        const key = "primitive_"+shape+"_add";
        ops[key] = mesh[key] = mesh[shape] = add("mesh."+key);
    }
    const D = group("bpy.data",{
        objects:group("bpy.data.objects",{
            get:object,
            remove:(o,opts={})=>{
                if (Object.keys(opts).some(k=>k!=="do_unlink")) return call("unsupported",{path:"objects.remove options"});
                call("object.remove",{object:o.name});
            }
        }),
    });
    const C = group("bpy.context",{get active_object(){return active();},get object(){return active();}});
    const camera = add("camera.add"), light = add("light.add");
    const join = (options = {},ctx,...extra) => {
        const selected = ctx?.selected_objects;
        if (extra.length || !options || Object.keys(options).length ||
            !Array.isArray(selected) || !selected.length || !ctx.active_object ||
            selected[0] !== ctx.active_object || selected.some(o=>!o || typeof o.name!=="string") ||
            Object.keys(ctx).some(k=>k!=="active_object" && k!=="selected_objects"))
            return call("unsupported",{path:"bpy.ops.object.join context"});
        call("object.join",{objects:selected.map(o=>o.name)});
    };
    const bpy = group("bpy", {context:C,data:D,ops:group("bpy.ops",{
        mesh:group("bpy.ops.mesh",ops),
        object:group("bpy.ops.object",{camera_add:camera,light_add:light,join})
    })});
    const ba = group("ba", {
        mesh:group("ba.mesh",mesh),
        object:group("ba.object",{transform:command("object.transform"),remove:command("object.remove")}),
        material:group("ba.material",{create:command("material.create")}),
        camera:group("ba.camera",{add:camera}),
        light:group("ba.light",{add:light}),
        session:group("ba.session",{
            reset:command("session.reset"),
            save:command("session.save"),
        }),
        export:group("ba.export",{glb:command("export.glb")})
    });
    return {ba,bpy,D,C};
})();

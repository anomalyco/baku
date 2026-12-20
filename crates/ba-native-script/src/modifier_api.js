// The shape of the serializable records is the modifier command schema.
// Never pass host-backed values or live object wrappers through JSON.
const modifierDefaults={
    BOOLEAN:{operation:"DIFFERENCE",solver:"EXACT",operand_type:"OBJECT",object:null,collection:null},
    SUBSURF:{levels:1,render_levels:2,subdivision_type:"CATMULL_CLARK"},
    MIRROR:{use_axis:[true,false,false],use_mirror_merge:true,merge_threshold:0.001},
    ARRAY:{count:2,use_relative_offset:true,relative_offset_displace:[1,0,0],
        use_constant_offset:false,constant_offset_displace:[1,0,0],use_merge_vertices:false,merge_threshold:0.01},
    SOLIDIFY:{thickness:0.01,offset:-1,use_rim:true},
    BEVEL:{width:0.1,segments:1,limit_method:"ANGLE",angle_limit:Math.PI/6,affect:"EDGES"},
    DISPLACE:{strength:1,mid_level:0.5,direction:"NORMAL"},
    TRIANGULATE:{quad_method:"BEAUTY",ngon_method:"BEAUTY"}
};
function modifierList(o){
    const path="bpy.types.Object.modifiers";
    const view=m=>wrap(m,raw=>{
        const fields={get name(){return raw.name;},get type(){return raw.type;}};
        if(raw.type==="BOOLEAN"){
            for(const key of ["object","collection"])Object.defineProperty(fields,key,{
                get:()=>raw[key]===null?null:D[key==="object"?"objects":"collections"].get(raw[key]),
                set:value=>{raw[key]=value?.name??null;changed();}
            });
        }
        return bag(path+"."+raw.type,raw,fields);
    });
    return list(path,()=>o.modifiers,view,{
        new:(name,type)=>{
            if(typeof name==="object")({name,type}=name);
            if(o.type!=="MESH" || !Object.hasOwn(modifierDefaults,type))return unsupported(path+".new: "+type);
            const raw={name:unique(o.modifiers,name),type,...JSON.parse(JSON.stringify(modifierDefaults[type]))};
            o.modifiers.push(raw);changed();return view(raw);
        },
        remove:mod=>{
            const index=o.modifiers.findIndex(m=>view(m)===mod);
            if(index===-1)throw new Error("modifier not found");
            o.modifiers.splice(index,1);changed();
        },
        clear:()=>{o.modifiers.length=0;changed();}
    });
}
function applyModifier(options={},ctx={}){
    check("modifier_apply",options,["modifier"]);
    check("modifier_apply context",ctx,["active_object","object","selected_objects"]);
    const ob=ctx.object || ctx.active_object || active();
    if(!ob)return unsupported("modifier_apply context");
    const o=find(state.objects,ob.name);
    const index=o.modifiers.findIndex(m=>m.name===options.modifier);
    if(index<0)throw new Error("modifier not found");
    if(index>0)return unsupported("modifier_apply: non-leading modifier");
    const m=o.modifiers[index];
    if(m.type==="BOOLEAN" && !["UNION","INTERSECT","DIFFERENCE"].includes(m.operation))
        return unsupported("BooleanModifier.operation: "+m.operation);
    const result=call("studio.apply",{object:o.name,modifier:m});
    o.faces=result?.faces??null;
    o.modifiers.splice(index,1);
    changed();
    return ["FINISHED"];
}

// Linear RGB, metallic, roughness, coat, transmission, IOR, relief, frequency.
const shapePresets={
    steel:[[0.56,0.57,0.58],1,0.32,0,0,2.5,0.015,180],
    brushed_steel:[[0.62,0.63,0.64],1,0.42,0,0,2.5,0.05,240],
    chrome:[[0.88,0.89,0.90],1,0.05,0,0,2.5,0.004,120],
    aluminum:[[0.77,0.78,0.80],1,0.28,0,0,2.5,0.02,160],
    gold:[[1.0,0.766,0.336],1,0.18,0,0,2.5,0.008,140],
    brass:[[0.88,0.67,0.30],1,0.24,0,0,2.5,0.012,150],
    copper:[[0.955,0.638,0.538],1,0.28,0,0,2.5,0.012,150],
    glass:[[0.92,0.96,0.95],0,0.03,0,1,1.5,0.004,90],
    tinted_glass:[[0.42,0.68,0.64],0,0.06,0.35,1,1.5,0.005,90],
    water:[[0.62,0.82,0.92],0,0.02,0,1,1.333,0.006,70],
    plastic:[[0.65,0.06,0.05],0,0.38,0.3,0,1.46,0.01,200],
    rubber:[[0.028,0.028,0.032],0,0.82,0,0,1.52,0.04,60],
    leather:[[0.20,0.09,0.045],0,0.58,0.08,0,1.5,0.12,55],
    crimson_clearcoat:[[0.42,0.012,0.028],0.25,0.24,1,0,1.5,0.008,160],
    ceramic:[[0.82,0.81,0.77],0,0.18,0.55,0,1.52,0.015,180],
    wood:[[0.34,0.17,0.075],0,0.62,0.08,0,1.5,0.09,18],
    walnut:[[0.13,0.06,0.028],0,0.55,0.12,0,1.5,0.08,22],
    oak:[[0.45,0.27,0.13],0,0.64,0.05,0,1.5,0.10,20],
    marble:[[0.82,0.80,0.77],0,0.20,0.35,0,1.5,0.015,8],
    concrete:[[0.36,0.36,0.34],0,0.86,0,0,1.5,0.14,32],
    terracotta:[[0.55,0.20,0.10],0,0.72,0.04,0,1.5,0.12,45],
    fabric:[[0.16,0.19,0.26],0,0.90,0,0,1.45,0.16,120],
    carbon:[[0.022,0.024,0.028],0.25,0.30,0.85,0,1.52,0.04,150],
    neon:[[0.12,1,0.55],0,0.25,0.4,0,1.5,0.02,140]
};
const shapeMaterialKeys=["color","metallic","roughness","clearcoat","transmission","ior","emission","bump"];

function shapeNumber(n,label,max=1,min=0){
    if(!Number.isFinite(n)||n<min||n>max)throw new TypeError("ba.mat "+label+": use a number in "+min+".."+max);
    return n;
}
function shapeColor(c){
    if(typeof c==="string" && /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(c)){
        const hex=c.length===4?c.slice(1).split("").map(x=>x+x).join(""):c.slice(1);
        return [0,2,4].map(i=>{
            const x=parseInt(hex.slice(i,i+2),16)/255;
            return x<=.04045 ? x/12.92 : Math.pow((x+.055)/1.055,2.4);
        });
    }
    if(!Array.isArray(c)||c.length!==3)throw new TypeError("ba.mat color: use linear [r,g,b] or #rrggbb");
    return c.map(v=>shapeNumber(v,"color"));
}
function shapeMat(name,overrides={}){
    if(name && typeof name==="object" && !Array.isArray(name)){
        const {preset="plastic",...fields}=name;
        return shapeMat(preset,{...fields,...overrides});
    }
    if(typeof name!=="string" || !Object.hasOwn(shapePresets,name))
        throw new TypeError("ba.mat: choose a preset: "+Object.keys(shapePresets).join(", "));
    if(!overrides || typeof overrides!=="object" || Array.isArray(overrides))
        throw new TypeError("ba.mat: use {color, roughness, ...} overrides");
    const spec={preset:name};
    for(const key of Object.keys(overrides)){
        if(!shapeMaterialKeys.includes(key))
            throw new TypeError("ba.mat "+key+": use "+shapeMaterialKeys.join(", "));
        const v=overrides[key];
        if(key==="color")spec.color=shapeColor(v);
        else if(key==="ior")spec.ior=shapeNumber(v,key,3,1);
        else if(key==="emission"){
            if(typeof v==="number")spec.emission=shapeNumber(v,key,1000);
            else if(v && v.color!==undefined)spec.emission={color:shapeColor(v.color),strength:shapeNumber(v.strength??1,key,1000)};
            else if(Array.isArray(v) && v.length===3){
                const strength=Math.max(1,...v.map(c=>shapeNumber(c,"emission",1000)));
                spec.emission={color:v.map(c=>c/strength),strength};
            }else spec.emission={color:shapeColor(v),strength:1};
        }else spec[key]=shapeNumber(v,key);
    }
    return spec;
}
function shapeMaterial(spec){
    const {preset}=spec;
    const [rgb,metal,rough,coat,transmit,index,height,grain]=shapePresets[preset];
    const {color=rgb,metallic=metal,roughness=rough,clearcoat=coat,transmission=transmit,
        ior=index,bump=height,emission=preset==="neon"?8:0}=spec;
    const emissionColor=emission.color??color;
    const strength=emission.strength??emission;
    const sig=JSON.stringify([preset,color,metallic,roughness,clearcoat,transmission,ior,bump,emissionColor,strength]);
    const existing=state.materials.find(m=>m.shape_sig===sig);
    if(existing)return existing.name;
    const name=unique(state.materials,preset);
    const tree={nodes:[],links:[],next:1};
    const add=(type,values={},x=0,y=0)=>{
        const [name,inputs,outputs,props]=catalog[type];
        const n={id:tree.next++,name,type:"ShaderNode"+type,props:{location:[x,y],label:"",...props},
            inputs:inputs.map(v=>{
                const [name,initial]=typeof v==="string"?[v]:v;
                const value=values[name]??initial;
                return value===undefined?{name}:{name,value};
            }),outputs:outputs.map(name=>({name}))};
        tree.nodes.push(n);
        return n;
    };
    const connect=(a,out,b,input)=>tree.links.push({from:a.id,to:b.id,out,input,
        out_index:a.outputs.findIndex(o=>o.name===out),input_index:b.inputs.findIndex(i=>i.name===input)});
    const surface=add("BsdfPrincipled",{"Base Color":[...color,1],"Metallic":metallic,"Roughness":roughness,
        "IOR":ior,"Transmission Weight":transmission,"Coat Weight":clearcoat,
        "Emission Color":[...emissionColor,1],"Emission Strength":strength},0,100);
    connect(surface,"BSDF",add("OutputMaterial",{},340,100),"Surface");
    const stone=preset==="marble",wood=["wood","walnut","oak"].includes(preset);
    if(bump>0 || wood || stone){
        const noise=add("TexNoise",{Scale:grain,Detail:3,Roughness:.55},-720,100);
        if(bump>0){
            const relief=add("Bump",{Strength:bump,Distance:.002},-360,-220);
            connect(noise,"Fac",relief,"Height");
            connect(relief,"Normal",surface,"Normal");
        }
        if(wood || stone){
            const ramp=add("ValToRGB",{},-360,160);
            const stops=stone?[[.3,1.1],[.48,1],[.5,.53],[.514,.9],[.68,1.12]]:
                [[.25,.62],[.44,.86],[.47,.68],[.51,1],[.7,1.36]];
            ramp.ramp={interpolation:"LINEAR",color_mode:"RGB",elements:stops.map(([position,k])=>
                ({position,color:[...color.map(c=>Math.min(1,c*k)),1]}))};
            connect(noise,"Fac",ramp,"Fac");
            connect(ramp,"Color",surface,"Base Color");
        }
    }
    state.materials.push({...materialDefaults(),name,use_nodes:true,tree,diffuse_color:[...color,1],
        metallic,roughness,noise_scale:grain,bump_strength:bump,emission_color:emissionColor,
        emission_strength:strength,transmission,ior,clearcoat,shape_sig:sig});
    changed();
    return name;
}

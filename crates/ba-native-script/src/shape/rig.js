// Delay rig creation until export or end of script: the floor and lights
// follow the finished subject even when studio() precedes the first commit.
let shapeRig=null,shapeView=null,shapeApplied=false;
function shapeReset(){shapeRig=null;shapeView=null;shapeApplied=false;}
function shapeStudio(preset="product"){
    if(!["product","daylight","dramatic"].includes(preset))
        throw new TypeError("ba.studio: choose product, daylight or dramatic");
    shapeRig=preset;shapeApplied=false;
}
function shapeFrame(target="all",opts={}){
    if(!opts || typeof opts!=="object" || Array.isArray(opts))
        throw new TypeError("ba.camera.frame: use {azimuth,elevation,fov,fill}");
    for(const key of Object.keys(opts))if(!["azimuth","elevation","fov","fill"].includes(key))
        throw new TypeError("ba.camera.frame: use azimuth, elevation, fov or fill");
    const {azimuth=32,elevation=19,fov=36,fill=.86}=opts;
    if(![azimuth,elevation,fov,fill].every(Number.isFinite) || Math.abs(elevation)>90 ||
       fov<=0 || fov>=175 || fill<=0 || fill>1)
        throw new RangeError("ba.camera.frame: use finite degrees, elevation ±90, 0<fov<175 and 0<fill≤1");
    let box=null;
    if(target!=="all" && target!=null){
        const list=Array.isArray(target)?target:[target];
        if(!list.length)throw new TypeError("ba.camera.frame: select at least one shape or 'all'");
        for(const item of list){
            shapeId(item);
            const b=item.stats().bbox;
            if(!box)box=b;
            else for(let i=0;i<3;i++){
                box.min[i]=Math.min(box.min[i],b.min[i]);
                box.max[i]=Math.max(box.max[i],b.max[i]);
            }
        }
    }
    shapeView={box,azimuth,elevation,fov,fill};shapeApplied=false;
}
function shapeFinish(){
    if((!shapeView && !shapeRig) || (shapeApplied && !dirty))return;
    const all=shapeBounds()??shapeView?.box??(shapeRig?{min:[-.5,-.5,0],max:[.5,.5,1]}:null);
    if(!all)throw new TypeError("ba.camera.frame: commit a subject or pass a shape");
    const center=b=>b.min.map((v,i)=>(v+b.max[i])/2);
    if(shapeRig){
        const [x,y,z]=center(all);
        const size=Math.max(...all.max.map((v,i)=>v-all.min[i]));
        const dark=shapeRig==="dramatic",sun=shapeRig==="daylight";
        for(const item of state.objects.filter(o=>o.studioRig))remove(item);
        const floor=mesh.cube({name:"Studio Ground",size:1,scale:[size*90,size*90,size*.01],
            location:[x,y,all.min[2]-size*.00501]});
        find(state.objects,floor.object).studioRig=true;
        const shade=dark?[.038,.04,.045]:sun?[.52,.51,.48]:[.48,.49,.5];
        find(state.objects,floor.object).material=shapeMaterial(shapeMat("plastic",{color:shade,metallic:0,roughness:.67,clearcoat:0,bump:0}));
        const area=(name,dx,dy,dz,power,width,color)=>{
            const location=[x+dx*size,y+dy*size,z+dz*size];
            const rotation=[Math.atan2(Math.hypot(dx,dy),dz),0,Math.atan2(dx,-dy)];
            const light=addSpecial("LIGHT",{name,type:"AREA",location,rotation,color,energy:power*size*size,size:width*size});
            find(state.objects,light.object).studioRig=true;
        };
        area("Key",-1.1,-1.25,1.65,sun?170:130,dark ? .72 : 1.55,[1,.92,.82]);
        area("Fill",1.4,-.6,.65,dark?9:55,1.35,[.78,.87,1]);
        area("Rim",.5,1.35,1.25,dark?170:115,1.15,[1,.96,.89]);
        state.scene.view_settings.view_transform="AgX";
        if(!shapeView && !state.scene.camera)shapeFrame();
        changed();
    }
    if(shapeView){
        const {box,azimuth,elevation,fov,fill}=shapeView;
        const b=box??all,mid=center(b);
        const yaw=azimuth*Math.PI/180,pitch=elevation*Math.PI/180;
        const c=Math.cos(yaw),s=Math.sin(yaw),h=Math.cos(pitch),v=Math.sin(pitch);
        const dir=[s*h,-c*h,v],right=[c,s,0],up=[-s*v,c*v,h];
        const {resolution_x:w,resolution_y:r}=state.scene.render;
        const slope=Math.tan(fov*Math.PI/360);
        let distance=0;
        for(let mask=0;mask<8;mask++){
            const p=mid.map((m,i)=>((mask&(1<<i))?b.max[i]:b.min[i])-m);
            const dot=a=>a[0]*p[0]+a[1]*p[1]+a[2]*p[2];
            distance=Math.max(distance,dot(dir)+Math.max(Math.abs(dot(right))*Math.max(1,r/w),
                Math.abs(dot(up))*Math.max(1,w/r))/(slope*fill));
        }
        const location=mid.map((m,i)=>m+distance*dir[i]);
        for(const item of state.objects.filter(o=>o.studioView))remove(item);
        const camera=addSpecial("CAMERA",{name:"Studio Camera",location,rotation:[Math.PI/2-pitch,0,yaw],lens:18/slope});
        state.scene.camera=camera.object;
        find(state.objects,camera.object).studioView=true;
        const data=find(state.cameras,find(state.objects,camera.object).data);
        data.clip_start=distance*.0001;
        data.clip_end=distance*100;
        changed();
    }
    shapeApplied=true;
}

// The JS facet owns styling; immutable native handles share geometry until
// an operation changes it. Never marshal vertex arrays to inspect a shape.
function shapeBounds(){
    __flush();
    return __call("shape",{kind:"bounds"});
}
function shapeId(value){
    if(!(value instanceof Shape))throw new TypeError("ba.shape: pass another shape, e.g. ba.shape.box(1)");
    return value.id;
}
function shapeCall(kind,args,opts={},id=null,target=null){
    if(!opts || typeof opts!=="object" || Array.isArray(opts))
        throw new TypeError("ba.shape."+kind+": pass options as {key:value}");
    return __call("shape",{kind,args,opts,id,target});
}
class Shape {
    constructor(id,surface,angle=35){
        this.id=id;
        this.surface=surface;
        this.angle=angle;
        Object.freeze(this);
    }
}
Shape.prototype.stats=function(){return shapeCall("stats",[],{},this.id);};
Shape.prototype.mat=function(spec,overrides){
    const surface=shapeMat(spec,overrides);
    return new Shape(this.id,surface,this.angle);
};
Shape.prototype.smooth=function(angle=35){
    if(!Number.isFinite(angle)||angle<0||angle>180)throw new TypeError("ba.shape.smooth: use degrees from 0 to 180");
    return new Shape(this.id,this.surface,angle);
};
Shape.prototype.flat=function(){return new Shape(this.id,this.surface,null);};
Shape.prototype.commit=function(name){
    drain();
    const n=unique(state.objects,name);
    const material=this.surface==null?null:shapeMaterial(this.surface);
    const result=__call("shape",{kind:"commit",id:this.id,name:n});
    const rec=registerMesh(result.object);
    rec.shape=true;
    rec.material=material;
    rec.smooth=this.angle!==null;
    if(rec.smooth)rec.angle=this.angle*Math.PI/180;
    selectOnly(rec);
    return this;
};
for(const kind of ["move","rot","scale","mirror","array","radial","z0","bevel","fillet","solidify","subsurf","shell","on","align","add","cut","intersect","join"]){
    Shape.prototype[kind]=function(...args){
        let target=null,opts={};
        if(["add","cut","intersect","on"].includes(kind)){
            target=shapeId(args[0]);
            args[0]=target;
            if(args.length===2)opts=args.pop();
        }else if(kind==="shell" && args.length===2)opts=args.pop();
        else if(kind==="align" && args[2] instanceof Shape){
            target=shapeId(args[2]);
            args[2]=target;
        }else if(kind==="join"){
            args=[(Array.isArray(args[0])&&args.length===1?args[0]:args).map(shapeId)];
        }
        const id=shapeCall(kind,args,opts,this.id,target);
        return new Shape(id,this.surface,this.angle);
    };
}
const shapeBuilders={};
for(const kind of ["box","cyl","cone","sphere","icosphere","torus","pipe","polygon","plane","revolve","extrude2d","tube","arcTube","sweep","loft","sdf","spline"]){
    shapeBuilders[kind]=(...args)=>{
        const last=args[args.length-1];
        const opts=last && typeof last==="object" && !Array.isArray(last)?{...args.pop()}:{};
        const surface=opts.mat;
        delete opts.mat;
        const result=shapeCall(kind,args,opts);
        if(kind==="spline")return result;
        const shape=new Shape(result,null);
        return surface===undefined?shape:shape.mat(surface);
    };
}

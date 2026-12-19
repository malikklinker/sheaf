// @ribbons(640, 90)
struct Timing {
    time: f32,
    // @range(-1.57, 1.57)
    tilt: f32,
    // @range(0.25, 1.2)
    spread: f32,
    // @range(0.05, 0.3)
    // @default(0.142)
    radius: f32,
}
@group(0) @binding(0) var<uniform> u: Timing;
const tau = 6.28318530718;
struct V {
    @builtin(position) pos: vec4f,
    @location(0) side: f32,
    @location(1) light: vec3f,
}

fn spin(p: vec2f, a: f32) -> vec2f {
    return p * cos(a) + vec2f(-p.y,p.x)*sin(a);
}

// Offset adjacent windings in the meridional direction.
fn knot(t: f32, f: f32, phase: f32) -> vec3f {
    let a = 2.*t;
    let b = 3.*t + f * (u.spread+0.21*sin(phase*2.-a));
    let r = 2.+cos(b);
    let p = vec3f(r*cos(a),r*sin(a),sin(b));
    let yz = spin(p.yz,u.tilt);
    let xz = spin(vec2f(p.x,yz.y),0.49*sin(phase*2.));
    let xy = spin(vec2f(xz.x,yz.x),tau/4. + phase);
    return vec3f(xy*(1.0+0.053*xz.y),xz.y);
}

@vertex
fn lines(@builtin(vertex_index) vi:u32, @builtin(instance_index) i:u32) -> V {
    let t = tau*f32(vi/2u)/640.;
    let phase = u.time*tau/12.;
    let side = f32(vi%2u)*2.-1.;
    let f = f32(i%45u)/22.-1.;
    let p = knot(t,f,phase);
    let dp = knot(t+0.003,f,phase)-knot(t-0.003,f,phase);
    let normal = normalize(vec2f(-dp.y,dp.x));
    let core = i < 45u;
    let edge = abs(f) > 0.999;
    let leader = i%45u == 22u;
    let beacon = pow(0.5+0.5*cos(t-phase),2300.);
    let w = select(10.,select(1.2,2.1,leader||edge),core) + select(0.,beacon*select(15.,3.,core),leader);
    let pos = p.xy*u.radius + normal*w*side/864.;
    let ndc = vec2f(pos.x,pos.y*0.6)*2.;
    let mixval = 0.5+0.5*cos(3.*t-2.*phase+f*1.5);
    let warm = vec3f(1.,0.32,0.067);
    let cool = mix(vec3f(0.11,0.26,0.87),vec3f(0.085,0.91,0.76),mixval);
    let tint = mix(cool,warm,smoothstep(0.15,0.78,f));
    let depth = exp(0.82*p.z);
    let pulse = pow(0.5+0.5*cos(6.*t-6.*phase-14.*f),120.);
    var light = tint*(0.086 + 0.43*pulse)*depth;
    if edge { light = tint*0.57*depth; }
    if leader { light = vec3f(0.7,0.99,0.9)*0.45*depth; }
    if leader { light += vec3f(1.,0.72,0.32)*beacon*16.; }
    return V(vec4f(ndc,0.,1.),side,light*select(0.055,1.,core));
}

@fragment
fn fs_main(in: V) -> @location(0) vec4f {
    let coverage = max(0.,1.-abs(in.side));
    return vec4f(in.light*coverage,coverage);
}

// @ribbons(1, 768)
// Each four-vertex strip is a pair of triangles. The inner four rows form D.
struct Clock { time: f32 }
@group(0) @binding(0) var<uniform> u: Clock;
const tau = 6.283185307;
struct Vertex {
    @builtin(position) pos: vec4f,
    @location(0) local: vec2f,
    @location(1) grid: vec2f,
    @location(2) xyz: vec3f,
}

@vertex
fn tile(@builtin(vertex_index) i:u32, @builtin(instance_index) n:u32) -> Vertex {
    let t = u.time;
    let corner = vec2f(f32(i%2u), f32(i/2u));
    let grid = vec2f(f32(n%64u), f32(n/64u)) + corner;
    let r = grid.y/12.;
    let a = tau*grid.x/64. + .042*grid.y + .09*t;
    let radius = r*(1. + .056*sin(3.*a+.43*t) + .04*cos(5.*a-.54*t));
    let h = r*(.22*sin(2.*a-.43*t) + .12*cos(3.*a+.38*t) + .06*sin(9.*r-t));
    let p = vec3f(radius*cos(a),radius*sin(a),h);
    let tilt = .73 + .22*sin(t*.51);
    let projected = vec2f(p.x, p.y*cos(tilt) + p.z*sin(tilt));
    let roll = .18*sin(t*.35);
    let xy = projected*cos(roll) + vec2f(-projected.y,projected.x)*sin(roll);
    return Vertex(vec4f(xy*vec2f(.79,.478)-vec2f(0.,.064),0.,1.),corner,grid,p);
}

fn beam(d:f32) -> f32 {
    return 1.7*exp(-.52*d*d) + .34*exp(-.3*abs(d));
}

@fragment
fn fs_main(v:Vertex) -> @location(0) vec4f {
    let t = u.time;
    let g = v.grid;
    let q = v.local;
    let scale = max(fwidth(q),vec2f(.0001));
    let rim = min(q,1.-q)/scale;
    let diagonal = abs(q.x+q.y-1.)/max(.0001,fwidth(q.x+q.y));
    let dist = min(min(rim.x,rim.y),diagonal);
    let normal = normalize(cross(dpdx(v.xyz),dpdy(v.xyz)));
    let facet = abs(dot(normal, normalize(vec3f(-.7,.8,1.))));
    let in_disk = g.y<4.;
    let sector = floor(g.x);
    let band = smoothstep(9.8,10.5,t)*(1.-smoothstep(14.,15.,t));
    let sweep = 64.*smoothstep(10.,13.8,t);
    let cap = 64.*smoothstep(15.5,19.65,t);
    let added = smoothstep(sector,sector+1.,cap);
    let pink = vec3f(1.,.085,.34);
    let ice = vec3f(.035,.62,1.);
    let violet = vec3f(.51,.27,1.);
    let pearl = vec3f(.28,.92,.78);
    let phase = .5+.5*cos(2.*g.x*tau/64.-.75*t+.37*g.y);
    let fill = band*smoothstep(sector,sector+1.,sweep);
    let tint = select(mix(ice,violet,phase),mix(pink,violet,.47),in_disk);
    let face = .016+.086*facet*facet + fill*.23 + select(0.,.23,in_disk);
    let edge = .34*exp(-2.4*dist*dist);
    let dot_light = .95*exp(-.73*dot(rim,rim));
    var col = tint*(face+edge+dot_light)*(.62+.38*facet);
    col += pearl*band*exp(-.45*abs(g.x-sweep))*smoothstep(0.,3.,sweep)*(1.-smoothstep(61.,64.,sweep));
    if in_disk {
        col += pink*exp(-.5*abs(g.x-cap))*(1.-smoothstep(61.,64.,cap));
        col *= added;
    }

    // A moving point and its tail trace each oriented boundary circle.
    for (var j=0; j<2; j++) {
        let outer = j==1;
        let color = select(pink,ice,outer);
        let y = select(4.,12.,outer);
        let d = (g.y-y)/scale.y;
        let elapsed = t-select(.25,5.25,outer);
        let head = elapsed/3.5;
        let x = g.x/64.;
        let ink = smoothstep(x-.012,x+.012,head);
        let arc = fract(head-x);
        let pulse = exp(-arc*19.);
        let fade = 1.-.75*smoothstep(21.,24.8,t);
        let weight = ink*fade*select(1.,.58,in_disk);
        col += weight*color*(beam(d)*(1.5+3.*pulse)+.43*exp(-.06*d*d));
        let point = vec2f(64.*min(arc,1.-arc)/scale.x,d);
        col += weight*vec3f(2.5)*exp(-.034*dot(point,point));
    }
    return vec4f(col,1.);
}

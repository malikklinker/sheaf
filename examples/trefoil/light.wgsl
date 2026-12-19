@group(0) @binding(0) var silk: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct Timing { resolution: vec2f, time: f32, pad: f32 }
@group(0) @binding(2) var<uniform> u: Timing;

const tau = 6.28318530718;
const honey = vec3f(1.,0.41,0.112);
const jade = vec3f(.09,.8,.65);

fn orbit(p:vec2f, a:f32) -> f32 {
    let v = vec2f(cos(a),-sin(a));
    let dist = length(p-v*30.);
    let line = length(p-v*clamp(dot(p,v),0.,30.));
    return 0.23*(1.-smoothstep(0.,1.7,abs(length(p)-30.))) +
        .4*(1.-smoothstep(0.,1.6,line)) +
        1.6*(1.-smoothstep(4.,5.,dist)) + .41*exp(-dist*.14) +
        .8*(1.-smoothstep(1.3,2.4,length(p)));
}

fn hash(p:vec2f) -> f32 {
    var q = fract(p.xyx * vec3f(.1031,.1030,.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x+q.y)*q.z);
}

@fragment
fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {
    let p = (uv-0.5)*vec2f(864.,1440.);
    let d = length(p);
    let phase = u.time*tau/12.;
    let fog = exp(-.000036*d*d);
    let grain = fract(52.982*fract(dot(uv*u.resolution,vec2f(.06711,.005837))))-.5;
    var bg = vec3f(.006,.006,.012)+vec3f(.008,.017,.022)*fog + grain*.0025;

    // A fixed, engraved scale. The long hand marks t on the same period as the tracer.
    let radius = 401.;
    if abs(d-radius)<18. {
        let angle = atan2(p.x,-p.y);
        let tick = angle*180./tau;
        let major = (i32(round(tick))%15)==0;
        let w = select(4.,11.,major);
        let mark = (1.-smoothstep(w-1.,w,abs(d-radius)))*
            (1.-smoothstep(.0,1.4,abs(tick-round(tick))*14.));
        let head = pow(max(0.,cos(angle+phase)),70.);
        bg += honey*mark*(select(.063,.19,major)+head*.72);
        bg += vec3f(.022)*(1.-smoothstep(.0,1.1,abs(d-radius+12.)));
    }

    if abs(p.y)<444. {
        let cell = floor(p/37.);
        let seed = hash(cell);
        let point = (cell+0.12+0.76*vec2f(seed,hash(cell+7.)))*37.;
        let dist = length(p-point);
        let pulse = .5+.5*sin(phase*2.+seed*45.);
        bg += mix(honey,jade,seed)*(.025+.22*pulse*pulse)*exp(-dist*dist*.96);
    }

    if abs(p.y+482.)<60. {
        let a = vec2f(abs(p.x)-154.,p.y+482.);
        let warm = p.x<0.;
        let metal = select(jade,honey,warm);
        bg += metal*orbit(vec2f(p.x-select(154.,-154.,warm),a.y),phase*select(3.,2.,warm));
        bg += metal*.15*(1.-smoothstep(0.,1.3,abs(a.y)))*smoothstep(49.,51.,a.x)*(1.-smoothstep(52.,198.,a.x));
    }
    let c = textureSample(silk,samp,uv).rgb;
    return vec4f(bg+c,1.);
}

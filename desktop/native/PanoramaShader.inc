R"(
cbuffer Panorama : register(b1) {
    float4 dest;
    float4 bounds;
    float4 target;     // Physical pixel centre, reciprocal chart scale, projection kind.
    float4 source;     // Normalized texture centre and chart scale along each axis.
    float4 targetAxes;
    float4 rotation0;
    float4 rotation1;
    float4 rotation2;
    float4 sourceAxes;
    float4 options;    // Source kind, wrap, continuous sheet, heading in radians.
};
Texture2D<float4> overview : register(t0);
Texture2D<float4> detail : register(t1);
SamplerState panoramaSampler : register(s1);

static const float pi = 3.141592653589793;
static const float halfPi = 1.570796326794897;

float2 unitCircle(float angle) {
    // Preserve the side of the cut when angles round to exactly +/- pi.
    if (abs(angle) == pi)
        return float2(sign(angle) * 1.2246468e-16, -1);
    return float2(sin(angle), cos(angle));
}

float2 mercatorSinCos(float angle) {
    // sin(atan(sinh(angle))) and cos(atan(sinh(angle))), without overflow.
    float e = exp(-abs(angle));
    float denominator = 1 + e * e;
    return float2(sign(angle) * (1 - e * e), 2 * e) / denominator;
}

float3 chartRay(float2 p, int kind) {
    if (kind == 0)
        return normalize(float3(p, 1));
    if (kind == 4) {
        float r2 = dot(p, p);
        return float3(2 * p, 1 - r2) / (1 + r2);
    }
    if (kind == 6) {
        float2 x = mercatorSinCos(p.x);
        return float3(x.x, x.y * unitCircle(p.y));
    }
    float2 lon = unitCircle(p.x);
    float2 lat;
    if (kind == 1)
        lat = float2(p.y, 1) / length(float2(p.y, 1));
    else if (kind == 2)
        lat = float2(sin(p.y), max(6.123234e-17, cos(p.y)));
    else
        lat = mercatorSinCos(p.y);
    return float3(lon.x * lat.y, lat.x, lon.y * lat.y);
}

float inverseMercator(float component, float other, float radius) {
    // asinh(component / other), expressed without forming the large quotient.
    return sign(component) * log((radius + abs(component)) / other);
}

float4 encodedPixel(int2 at, int width) {
    if (options.y != 0)
        at.x = (at.x % width + width) % width;
    float4 sampleValue = overview.Load(int3(at, 0));
    return float4(sampleValue.rgb * sampleValue.a, sampleValue.a);
}

// Resample straight source ICC values in premultiplied form, matching
// desktop_framing.remap. Convert to the viewer's linear space afterwards.
float4 colorManaged(float2 uv) {
    uint width, height;
    overview.GetDimensions(width, height);
    float2 coord = uv * float2(width, height) - .5;
    if (coord.y <= -1 || coord.y >= height ||
        (options.y == 0 && (coord.x <= -1 || coord.x >= width)))
        return 0;
    int2 p = int2(floor(coord));
    float2 f = frac(coord);
    float4 a = lerp(encodedPixel(p, width), encodedPixel(p + int2(1,0), width), f.x);
    float4 b = lerp(encodedPixel(p + int2(0,1), width), encodedPixel(p + int2(1,1), width), f.x);
    float4 result = lerp(a, b, f.y);
    if (rotation1.w > 0) {
        // A 4x4 integral in source ICC space for one logical output pixel.
        // The detail texture skips empty rows. Keep the original alpha and
        // the original premultiplied interpolation on incomplete footprints.
        uint dw, dh;
        detail.GetDimensions(dw, dh);
        float2 center = (uv * float2(width,height) * 4 - float2(0, rotation1.w - 1)) / float2(dw,dh);
        float2 dx = ddx(center);
        float2 dy = ddy(center);
        if (result.a > .96 && max(abs(dx.x),abs(dy.x)) < .5) {
            float4 sum = 0;
            [unroll] for (int j=0; j<4; ++j)
                [unroll] for (int i=0; i<4; ++i)
                    sum += detail.SampleLevel(panoramaSampler,center + (i-1.5)*.25*dx + (j-1.5)*.25*dy,0);
            // INTER_AREA can round fully opaque RGBA16 by several dozen
            // codes at large non-integral ratios. Never change coverage.
            float weight = smoothstep(.96, .999, min(result.a, sum.a * (1.0 / 16.0)));
            result.rgb = lerp(result.rgb, (sum.rgb * (1.0 / 16.0)) * result.a, weight);
        }
    }
    if (result.a <= 0)
        return 0;
    float3 rgb = saturate(result.rgb / result.a);
    if (rotation0.w == 6)
        return float4(rgb, result.a);
    if (rotation0.w == 1) {
        rgb = pow(rgb, 563.0 / 256.0);
        rgb = float3(1.398355*rgb.r - .398355*rgb.g, rgb.g, 1.042929*rgb.b - .042929*rgb.g);
    } else if (rotation0.w == 4 || rotation0.w == 5) {
        // D50 ProPhoto RGB to linear sRGB, including white point adaptation.
        if (rotation0.w == 4)
            rgb = pow(rgb, 461.0 / 256.0);
        else
            rgb = lerp(rgb/16.0, pow(rgb, 1.8), step(1.0/32.0, rgb));
        rgb = mul(float3x3(2.0343144,-.72753584,-.30677825,
                           -.22879916,1.2317185,-.00291952,
                           -.0085659,-.15328327,1.1618493), rgb);
    } else {
        rgb = lerp(rgb/12.92, pow((rgb+.055)/1.055,2.4), step(.04045,rgb));
        if (rotation0.w == 3)
            rgb = mul(float3x3(1.224947,-.224947,0,
                               -.04205577,1.0420558,0,
                               -.01964076,-.07865077,1.0982914), rgb);
    }
    return float4(saturate(rgb) * result.a, result.a);
}

float4 panorama(float4 pos : SV_Position) : SV_Target {
    if (any(pos.xy < max(dest.xy, bounds.xy)) || any(pos.xy >= min(dest.xy + dest.zw, bounds.zw)))
        discard;
    float2 q = (pos.xy - target.xy) * target.z;
    float2 plane = q.x * targetAxes.xy + q.y * targetAxes.zw;
    int kind = int(target.w);
    if (kind == 1 || kind == 2 || kind == 5) {
        if ((options.z == 0 && abs(plane.x) > pi) || (kind == 2 && abs(plane.y) > halfPi))
            discard;
    } else if (kind == 6 && abs(plane.y) > pi) {
        discard;
    }

    float3 ray = chartRay(plane, kind);
    ray = ray.x * rotation0.xyz + ray.y * rotation1.xyz + ray.z * rotation2.xyz;

    kind = int(options.x);
    float2 mapped;
    if (options.z == 2) {
        // Preserve the original sheet exactly for a pure heading or reset.
        mapped = plane - float2(options.w, 0);
    } else if (kind == 0 || kind == 4) {
        float denominator = kind == 0 ? ray.z : 1 + ray.z;
        if (denominator <= 1e-10)
            discard;
        mapped = ray.xy / denominator;
    } else if (kind == 6) {
        float d = length(ray.yz);
        if (d == 0)
            discard;
        mapped = float2(inverseMercator(ray.x, d, length(ray)), atan2(ray.y, ray.z));
    } else {
        float d = length(ray.xz);
        float longitude = d > 0 ? atan2(ray.x, ray.z) : 0;
        if (options.z != 0)
            longitude += (2 * pi) * round((plane.x - options.w - longitude) / (2 * pi));
        if (d == 0 && kind != 2)
            discard;
        float latitude = kind == 1 ? ray.y / d : kind == 2 ? atan2(ray.y, d) :
                         inverseMercator(ray.y, d, length(ray));
        mapped = float2(longitude, latitude);
    }
    float2 uv = source.xy + source.zw *
        float2(dot(mapped, sourceAxes.xy), dot(mapped, sourceAxes.zw));
    if (!all(isfinite(uv)))
        discard;

    if (rotation0.w != 0)
        return colorManaged(uv);
    // This is a premultiplied linear texture. Border sampling contributes zero
    // RGB and Alpha and only longitude is periodic when the raw chart wraps.
    return overview.SampleLevel(panoramaSampler, uv, 0);
}
)"

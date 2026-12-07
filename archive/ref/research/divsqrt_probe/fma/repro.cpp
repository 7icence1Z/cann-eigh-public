// ??????? :3915 ? tn = x0*x0 + xn*xn ??????????? fma
float hyp_arg(float x0, float xn) { return x0 * x0 + xn * xn; }
float cf_scalar(float t, float r)  { return -0.5f * t * t * r; }
float cf_vector(float t, float r)  { return ((-0.5f * (t * t)) * r); }

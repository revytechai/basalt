// a fixture the precise-locals rule must refuse: a local float of an exact-exp style function that is not `precise`
float exp_bad(float x) {
    float k = roundEven(x * 1.44269504088896341);
    precise float r = fma(-k, 0.693145751953125, x);
    return r;
}

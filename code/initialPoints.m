function X0 = initialPoints(optimVars, preset, nRand, seed)

%INITIALPOINTS  Initial points of bayesopt: the Stage 1 preset first, then nRand random points.
%   X0 = initialPoints(optimVars, preset, nRand, seed)
%   optimVars : optimizableVariable array of the model
%   preset    : struct with one field per variable (Classification Learner preset of the Stage 1 candidate)
%   nRand     : number of additional random points (uniform; log-uniform for 'Transform','log'; integers rounded)
%   seed      : rng seed for the random points (reproducible); the global rng state is restored afterwards
%   The preset must lie inside the search ranges (checked), otherwise bayesopt could not use it.

    names = {optimVars.Name};
    assert(isempty(setxor(names, fieldnames(preset))), 'preset fields must match the optimizable variables.');
    s = rng; 
    rng(seed,"twister");
    X0 = table();
    for k = 1:numel(optimVars)
        v = optimVars(k); r = v.Range; p = preset.(v.Name);
        assert(p >= r(1) && p <= r(2), '[S3-R3] preset %s = %g is outside the search range [%g %g].', v.Name, p, r(1), r(2));
        if strcmp(v.Transform, 'log')
            u = exp(log(r(1)) + (log(r(2)) - log(r(1))) * rand(nRand, 1));
        else
            u = r(1) + (r(2) - r(1)) * rand(nRand, 1);
        end
        if strcmp(v.Type, 'integer'), u = round(u); end
        X0.(v.Name) = [p; u];
    end
    rng(s);
end

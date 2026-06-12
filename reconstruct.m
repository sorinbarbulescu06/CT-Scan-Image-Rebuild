function [x, info] = reconstruct(prob)
    % RECONSTRUCT  Student implementation of CT reconstruction
    %
    % Input:
    %   prob - Struct containing problem data:
    %         .b       - Projections (sinogram)
    %         .N       - Image size (N x N)
    %         .angles  - Projection angles
    %         .n_det   - Number of detectors
    %
    % Output:
    %   x    - Reconstructed image (vector or matrix)
    %   info - Struct containing reconstruction metadata (e.g., .iters)
    
    % Extract parameters from prob struct
    b = prob.b;
    N = prob.N;
    angles = prob.angles;
    n_det = prob.n_det;
    
    % Optional parameters (e.g. for multi-resolution)
    if isfield(prob, 'N_phys')
        N_phys = prob.N_phys;
    else
        N_phys = N; % Default to N if not provided
    end

    % --- Implementation Start ---
    % Dummy reconstruction: Zero image
    sigma = prob.sigma;
    delta = sqrt(length(angles) * n_det) * sigma;
    lbd = 0.001;
    x = zeros(N, N);
    x = x(:);
    margin = norm(forward_op(x, angles, N, n_det) - b);
    c = adjoint_op(b, angles, N, n_det);
    k = 0;
    max_iters = 200;
    tol = delta * 1e-5;
    while (margin > delta + tol) && (k < max_iters)
       k = k + 1;
       Ax = forward_op(x, angles, N, n_det); 
       margin_nou = norm(Ax - b);
       if (abs(margin_nou - margin) < 1e-7) && k ~= 1
          break;
       end
       margin = margin_nou;
       if margin <= delta, break; end

       lbd = 0.00001 * (margin / delta);
       dif = adjoint_op(Ax, angles, N, n_det);
       dif = dif + lbd * x;
       dif = c - dif;
       
       q = forward_op(dif, angles, N, n_det);
    alfa = (dif' * dif) / (norm(q)^2 + lbd * norm(dif)^2);

       x = x + alfa * dif;
       x = max(x, 0);
       x = min(x, prob.x_max);
    end
    x = reshape(x, N, N);
    info.iters = k;
    % --- Implementation End ---

    % Return metadata
    info.iters = k;
end

import torch
from torch.autograd import gradcheck

def distort_points_brown_conrady(points: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    """
    Batched Brown-Conrady forward distortion.
    points: (B, N, 2) normalized image coords
    coeffs: (B, 5)  -> [k1, k2, p1, p2, k3]
    returns: (B, N, 2) distorted coords
    """
    x = points[..., 0]  # (B, N)
    y = points[..., 1]  # (B, N)

    k1 = coeffs[:, 0:1]  # (B, 1) — broadcasts over N
    k2 = coeffs[:, 1:2]
    p1 = coeffs[:, 2:3]
    p2 = coeffs[:, 3:4]
    k3 = coeffs[:, 4:5]

    r2 = x**2 + y**2
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3

    x_dist = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
    y_dist = y * radial + p1 * (r2 + 2 * y**2) + 2 * p2 * x * y

    return torch.stack([x_dist, y_dist], dim=-1)


if __name__ == "__main__":
    torch.manual_seed(42)
    # float64 required for gradcheck numerical precision
    points = torch.randn(2, 4, 2, dtype=torch.float64, requires_grad=True)
    coeffs = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)

    result = gradcheck(
        distort_points_brown_conrady,
        (points, coeffs),
        eps=1e-6,
        atol=1e-4,
        raise_exception=True
    )
    print(f"gradcheck passed: {result}")
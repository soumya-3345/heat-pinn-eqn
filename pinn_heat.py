
import torch
from torch import nn


class HeatPINN(nn.Module):
    def __init__(self, hidden_units=32):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, hidden_units),
            nn.Tanh(),
            nn.Linear(hidden_units, hidden_units),
            nn.Tanh(),
            nn.Linear(hidden_units, 1)
        )

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.network(inputs)

def generate_collocation_points(n_points):
    x = torch.rand(n_points, 1)
    t = torch.rand(n_points, 1)

    return x, t

def generate_initial_points(n_points):
    x = torch.rand(n_points, 1)
    t = torch.zeros(n_points, 1)

    u = torch.sin(torch.pi * x)

    return x, t, u

def generate_boundary_points(n_points):
    t = torch.rand(n_points, 1)

    x_left = torch.zeros(n_points, 1)
    x_right = torch.ones(n_points, 1)

    u_left = torch.zeros(n_points, 1)
    u_right = torch.zeros(n_points, 1)

    return x_left,t , u_left, x_right,t ,u_right


def heat_equation_residual(model, x, t, alpha=0.01):
    x = x.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    u = model(x, t)

    u_t = torch.autograd.grad(
        outputs=u,
        inputs=t,
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )[0]

    u_x = torch.autograd.grad(
        outputs=u,
        inputs=x,
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )[0]

    u_xx = torch.autograd.grad(
        outputs=u_x,
        inputs=x,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True
    )[0]

    residual = u_t - alpha * u_xx

    return residual

def compute_losses(
    model,
    x_f, t_f,
    x_0, t_0, u_0,
    x_left, t_left, u_left,
    x_right, t_right, u_right,
    alpha=0.01):

    # 1. Physics loss
    residual = heat_equation_residual(model, x_f, t_f, alpha)
    loss_physics = torch.mean(residual ** 2)

    # 2. Initial-condition loss
    u_initial_pred = model(x_0, t_0)
    loss_initial = torch.mean((u_initial_pred - u_0) ** 2)

    # 3. Boundary-condition loss
    u_left_pred = model(x_left, t_left)
    u_right_pred = model(x_right, t_right)

    loss_boundary = (
        torch.mean((u_left_pred - u_left) ** 2)
        + torch.mean((u_right_pred - u_right) ** 2)
    )

    # Total loss
    loss_total = loss_physics + loss_initial + loss_boundary

    return loss_total, loss_physics, loss_initial, loss_boundary


def train_pinn(
    model,
    optimizer,
    x_f, t_f,
    x_0, t_0, u_0,
    x_left, t_left, u_left,
    x_right, t_right, u_right,
    epochs=5000
):
    history = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        (
            loss_total,
            loss_physics,
            loss_initial,
            loss_boundary
        ) = compute_losses(
            model,
            x_f, t_f,
            x_0, t_0, u_0,
            x_left, t_left, u_left,
            x_right, t_right, u_right
        )

        loss_total.backward()
        optimizer.step()

        history.append(loss_total.item())

        if (epoch + 1) % 500 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Total Loss: {loss_total.item():.6f} | "
                f"Physics: {loss_physics.item():.6f} | "
                f"Initial: {loss_initial.item():.6f} | "
                f"Boundary: {loss_boundary.item():.6f}"
            )

    return history

def train_pinn(
    model,
    optimizer,
    x_f, t_f,
    x_0, t_0, u_0,
    x_left, t_left, u_left,
    x_right, t_right, u_right,
    epochs=5000
):
    history = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        (
            loss_total,
            loss_physics,
            loss_initial,
            loss_boundary
        ) = compute_losses(
            model,
            x_f, t_f,
            x_0, t_0, u_0,
            x_left, t_left, u_left,
            x_right, t_right, u_right
        )

        loss_total.backward()
        optimizer.step()

        history.append(loss_total.item())

        if (epoch + 1) % 500 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Total Loss: {loss_total.item():.6f} | "
                f"Physics: {loss_physics.item():.6f} | "
                f"Initial: {loss_initial.item():.6f} | "
                f"Boundary: {loss_boundary.item():.6f}"
            )

    return history

if __name__ == "__main__":
    torch.manual_seed(42)

    model = HeatPINN(hidden_units=32)

    x = torch.tensor([[0.0], [0.25], [0.5], [0.75], [1.0]])
    t = torch.tensor([[0.0], [0.1], [0.2], [0.3], [0.4]])

    u = model(x, t)

    print("x shape:", x.shape)
    print("t shape:", t.shape)
    print("u shape:", u.shape)
    print("Predictions:\n", u)

    x_f, t_f = generate_collocation_points(1000)

    print("Collocation x shape:", x_f.shape)
    print("Collocation t shape:", t_f.shape)

    print("x range:", x_f.min().item(), x_f.max().item())
    print("t range:", t_f.min().item(), t_f.max().item())

    x_0, t_0, u_0 = generate_initial_points(5)

    print("Initial x shape:", x_0.shape)
    print("Initial t shape:", t_0.shape)
    print("Initial u shape:", u_0.shape)

    print("Initial x:\n", x_0)
    print("Initial t:\n", t_0)
    print("Initial u:\n", u_0)

    x_left, t_left, u_left, x_right, t_right, u_right = (
        generate_boundary_points(5)
    )

    print("Left x:\n", x_left)
    print("Left t:\n", t_left)
    print("Left u:\n", u_left)

    print("Right x:\n", x_right)
    print("Right t:\n", t_right)
    print("Right u:\n", u_right)

    print("Left shapes:", x_left.shape, t_left.shape, u_left.shape)
    print("Right shapes:", x_right.shape, t_right.shape, u_right.shape)

    model = HeatPINN(hidden_units=32)

    x_f, t_f = generate_collocation_points(1000)

    residual = heat_equation_residual(model, x_f, t_f)

    print("Residual shape:", residual.shape)
    print("Residual mean:", residual.mean().item())
    print("Residual MSE:", residual.pow(2).mean().item())

    model = HeatPINN(hidden_units=32)

    x_f, t_f = generate_collocation_points(1000)

    x_0, t_0, u_0 = generate_initial_points(200)

    (
        x_left, t_left, u_left,
        x_right, t_right, u_right
    ) = generate_boundary_points(200)

    (
        loss_total,
        loss_physics,
        loss_initial,
        loss_boundary
    ) = compute_losses(
        model,
        x_f, t_f,
        x_0, t_0, u_0,
        x_left, t_left, u_left,
        x_right, t_right, u_right
    )

    print("Total loss:", loss_total.item())
    print("Physics loss:", loss_physics.item())
    print("Initial loss:", loss_initial.item())
    print("Boundary loss:", loss_boundary.item())

    model = HeatPINN(hidden_units=32)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    history = train_pinn(
        model,
        optimizer,
        x_f, t_f,
        x_0, t_0, u_0,
        x_left, t_left, u_left,
        x_right, t_right, u_right,
        epochs=5000
    )

    import matplotlib.pyplot as plt

    # Create spatial points for evaluation
    x_test = torch.linspace(0, 1, 200).reshape(-1, 1)

    # Compare at four different times
    times = [0.0, 0.25, 0.5, 1.0]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    model.eval()

    for i, time in enumerate(times):
        t_test = torch.full_like(x_test, time)

        # PINN prediction
        with torch.no_grad():
            u_pred = model(x_test, t_test)

        # Analytical solution (evaluation only)
        u_exact = torch.exp(-0.01 * torch.pi ** 2 * t_test) * torch.sin(
            torch.pi * x_test
        )

        axes[i].plot(
            x_test.numpy(), u_exact.numpy(),
            label="Analytical solution"
        )
        axes[i].plot(
            x_test.numpy(), u_pred.numpy(),
            "--", label="PINN prediction"
        )

        axes[i].set_title(f"t = {time}")
        axes[i].set_xlabel("x")
        axes[i].set_ylabel("Temperature u(x,t)")
        axes[i].legend()
        axes[i].grid(True)

    plt.tight_layout()
    plt.show()

    # Quantitative evaluation
    x_test = torch.linspace(0, 1, 200).reshape(-1, 1)
    times = [0.0, 0.25, 0.5, 1.0]

    model.eval()

    for time in times:
        t_test = torch.full_like(x_test, time)

        with torch.no_grad():
            u_pred = model(x_test, t_test)
            u_exact = (
                    torch.exp(-0.01 * torch.pi ** 2 * t_test)
                    * torch.sin(torch.pi * x_test)
            )

            error = u_pred - u_exact

            rmse = torch.sqrt(torch.mean(error ** 2)).item()
            max_error = torch.max(torch.abs(error)).item()

        print(
            f"t={time:.2f} | "
            f"RMSE={rmse:.8f} | "
            f"Max Error={max_error:.8f}"
        )










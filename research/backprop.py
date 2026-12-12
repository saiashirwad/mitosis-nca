"""Predict first. Run from the project root with .venv/bin/python research/backprop.py."""

import argparse

import torch


def predict(prompt):
    if input(f"\n{prompt}\nYour prediction (Enter reveals, q stops) > ").strip().lower() == "q":
        raise SystemExit


def slope(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


def shared():
    predict("1. x = 1 + w + w. At w = 2, how much does x change if w increases by 0.01?")
    w = torch.tensor(2.0, requires_grad=True)
    x = 1 + w + w
    print("Each use adds 0.01. Total change = 0.02. The slope dx/dw is 2.")
    predict("Target = 8. Loss = (x - 8)². Which way should w move? Estimate dLoss/dw.")
    x.retain_grad()
    loss = (x - 8).square()
    loss.backward()
    print(f"Loss {loss.item():g}, dLoss/dx {x.grad.item():g}, dLoss/dw {w.grad.item():g}")
    print("Each path contributes 2(x - 8) × 1. Add them at w. A small increase lowers loss.")
    print("Backward computes slopes. An optimizer could then set w = w - rate × slope.")
    assert w.grad.item() == -12


def batch():
    predict(
        "2. Two cells have features [1, 2] and [3, 4]. Both use W = [[1], [0]] "
        "and b = 0. Predict the two outputs of X @ W + b."
    )
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    w = torch.tensor([[1.0], [0.0]], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    y = x @ w + b
    print("Outputs", y.flatten().tolist())
    predict("Loss = sum(y²). One shared bias shifts both outputs. What is dLoss/db?")
    g = 2 * y.detach()
    y.square().sum().backward()
    for name, manual, auto in [
        ("dX = G @ W.T", g @ w.detach().T, x.grad),
        ("dW = X.T @ G", x.detach().T @ g, w.grad),
        ("db = sum_rows(G)", g.sum(0), b.grad),
    ]:
        torch.testing.assert_close(manual, auto)
        print(name, manual.tolist())
    print("G = dLoss/dY. Each weight gets input × output sensitivity from every row.")
    print("For X [N,D], W [D,H], G [N,H], X.T @ G sums over N. Try mean instead of sum.")


def rollout():
    predict("3. x starts at 0. Repeat x = 0.5*x + w. Does dx/dw double from 2 to 4 steps?")
    for steps in (2, 4, 16):

        def run(w, n=steps):
            x = 0.0
            for _ in range(n):
                x = 0.5 * x + w
            return x

        w = torch.tensor(1.0, requires_grad=True)
        run(w).backward()
        upstream, grad = 1.0, 0.0
        for _ in range(steps):
            grad += upstream  # local derivative with respect to w is 1
            upstream *= 0.5  # local derivative with respect to the previous x
        numerical = slope(run, 1.0)
        print(
            f"{steps:2} steps   manual {grad:.6f}   torch {w.grad.item():.6f}   "
            f"finite difference {numerical:.6f}"
        )
        assert abs(grad - numerical) < 1e-6 and abs(grad - w.grad.item()) < 1e-9
    print("Earlier nudges shrink at every later step. Try 1.1 in both passes.")


def birth():
    predict(
        "4. Two parents score 0.8 and 0.6. One slot is free. Which parent wins? "
        "What is 1 - p.detach() + p for the winner?"
    )
    scores = torch.tensor([[0.8, 0.6]], requires_grad=True)

    def count_loss(values):
        b = 0  # one simulated organism in this batch
        parents = values[b].topk(1).indices  # both eligible throughout this example
        p = values[b, parents]
        mass = 1 - p.detach() + p
        return ((2 + mass.sum()) / 4 - 1).square()

    print(
        "The 0.8 parent wins. Its daughter weighs 1. detach keeps the value, "
        "but drops the backward path through the subtracted copy."
    )
    predict(
        "Two parents plus one daughter, target four. Loss = (total_mass/4 - 1)². "
        "What do autograd and a small real nudge each say about the winner?"
    )
    count_loss(scores).backward()
    fd = slope(lambda p: count_loss(torch.tensor([[p, 0.6]])).item(), 0.8)
    print("Autograd", scores.grad.tolist(), "Finite difference for winner", fd)
    print(
        "The surrogate passes 2 × (3/4 - 1) / 4 to the winner. A small real nudge "
        "changes no births. The other score has no path through this assignment."
    )
    torch.testing.assert_close(scores.grad, torch.tensor([[-0.125, 0.0]]))
    assert abs(fd) < 1e-8


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", nargs="?", type=int, choices=range(1, 5), default=1)
    torch.set_default_dtype(torch.float64)
    for exercise in [shared, batch, rollout, birth][parser.parse_args().start - 1 :]:
        exercise()

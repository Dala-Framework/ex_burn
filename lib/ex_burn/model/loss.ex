defmodule ExBurn.Model.Loss do
  @moduledoc false

  @spec compute(atom(), Nx.Tensor.t(), Nx.Tensor.t()) ::
          {:ok, Nx.Tensor.t()} | {:error, String.t()}
  def compute(:cross_entropy, pred, target) do
    pred_max = Nx.reduce_max(pred, axes: [-1], keep_axes: true)
    pred_stable = Nx.subtract(pred, pred_max)
    log_sum_exp = Nx.log(Nx.sum(Nx.exp(pred_stable), axes: [-1], keep_axes: true))
    log_probs = Nx.subtract(pred_stable, log_sum_exp)

    batch_size = Nx.shape(pred) |> elem(0)

    loss =
      if Nx.rank(target) == Nx.rank(pred) do
        Nx.sum(Nx.multiply(target, log_probs), axes: [-1])
        |> Nx.mean()
        |> Nx.negate()
      else
        batch_indices = Nx.iota({batch_size})
        indices = Nx.stack([batch_indices, target], axis: -1)

        Nx.gather(log_probs, indices)
        |> Nx.mean()
        |> Nx.negate()
      end

    {:ok, loss}
  end

  def compute(:mse, pred, target) do
    diff = Nx.subtract(pred, target)
    squared = Nx.multiply(diff, diff)
    {:ok, Nx.mean(squared)}
  end

  def compute(:binary_cross_entropy, pred, target) do
    eps = 1.0e-7
    pred_clamped = Nx.clip(pred, eps, 1.0 - eps)

    loss =
      Nx.add(
        Nx.multiply(target, Nx.log(pred_clamped)),
        Nx.multiply(Nx.subtract(1, target), Nx.log(Nx.subtract(1, pred_clamped)))
      )
      |> Nx.mean()
      |> Nx.negate()

    {:ok, loss}
  end

  def compute(loss_fn, _pred, _target),
    do: {:error, "Unsupported loss function: #{inspect(loss_fn)}"}
end

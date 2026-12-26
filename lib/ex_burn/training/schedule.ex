defmodule ExBurn.Training.Schedule do
  @moduledoc false

  alias ExBurn.Model

  @spec apply(Model.t(), term(), pos_integer(), pos_integer()) :: Model.t()
  def apply(%Model{} = model, nil, _epoch, _total), do: model

  def apply(
        %Model{optimizer_state: opt_state} = model,
        {:step, base_lr, step_size, gamma},
        epoch,
        _total
      ) do
    exponent = div(epoch - 1, step_size)
    new_lr = base_lr * :math.pow(gamma, exponent)
    %{model | optimizer_state: Map.put(opt_state, :learning_rate, new_lr)}
  end

  def apply(
        %Model{optimizer_state: opt_state} = model,
        {:exponential, base_lr, gamma},
        epoch,
        _total
      ) do
    new_lr = base_lr * :math.pow(gamma, epoch - 1)
    %{model | optimizer_state: Map.put(opt_state, :learning_rate, new_lr)}
  end

  def apply(%Model{optimizer_state: opt_state} = model, {:cosine, base_lr, min_lr}, epoch, total) do
    progress = (epoch - 1) / max(total - 1, 1)
    new_lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + :math.cos(:math.pi() * progress))
    %{model | optimizer_state: Map.put(opt_state, :learning_rate, new_lr)}
  end

  def apply(%Model{} = model, _other, _epoch, _total), do: model
end

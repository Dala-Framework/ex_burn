defmodule ExBurn.LoraTrainingTest do
  use ExUnit.Case
  alias ExBurn.Training.Optimizer

  test "lora adapter params update while base params remain frozen" do
    base = %{"dense.weight" => Nx.tensor([[1.0, 2.0], [3.0, 4.0]])}
    {:ok, cfg} = ExBurn.Lora.new(rank: 1, alpha: 1.0, target_keys: ["dense.weight"])

    model = %ExBurn.Model{
      axon_model: nil,
      axon_graph: nil,
      loss_fn: :mse,
      optimizer: :sgd,
      optimizer_state: nil,
      params: base,
      compiled: true,
      device: :cpu,
      weight_decay: 0.0,
      frozen_layers: MapSet.new(),
      predict_fn: nil
    }

    {:ok, model0} = ExBurn.Lora.apply_to_model(model, cfg)

    model0 = %{
      model0
      | optimizer_state: %{
          type: :sgd,
          learning_rate: 0.1,
          momentum: 0.0,
          nesterov: false,
          velocity: Map.new(model0.params, fn {k, v} -> {k, Nx.broadcast(0.0, Nx.shape(v))} end)
        }
    }

    grads = Map.new(model0.params, fn {k, v} -> {k, Nx.broadcast(1.0, Nx.shape(v))} end)
    model1 = Optimizer.step(model0, grads)

    assert Nx.to_flat_list(model1.params["dense.weight"]) == [1.0, 2.0, 3.0, 4.0]

    refute Nx.to_flat_list(model1.params["dense.weight.lora_a"]) ==
             Nx.to_flat_list(model0.params["dense.weight.lora_a"])
  end
end

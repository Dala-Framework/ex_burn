defmodule ExBurn.Training.ParamGroupsTest do
  use ExUnit.Case

  alias ExBurn.Training.Optimizer

  defp model(params) do
    %ExBurn.Model{
      axon_model: nil,
      axon_graph: nil,
      loss_fn: :mse,
      optimizer: :multi,
      optimizer_state: nil,
      params: params,
      compiled: true,
      device: :cpu,
      weight_decay: 0.0,
      frozen_layers: MapSet.new(),
      predict_fn: nil
    }
  end

  test "init_grouped_state validates unknown and overlapping keys" do
    params = %{"a" => Nx.tensor([1.0]), "b" => Nx.tensor([2.0])}

    assert_raise ArgumentError, ~r/unknown parameter group keys/, fn ->
      Optimizer.init_grouped_state(params, %{
        g1: %{keys: ["a", "c"], optimizer: :sgd, learning_rate: 0.1}
      })
    end

    assert_raise ArgumentError, ~r/overlapping parameter group keys/, fn ->
      Optimizer.init_grouped_state(params, %{
        g1: %{keys: ["a"], optimizer: :sgd, learning_rate: 0.1},
        g2: %{keys: ["a", "b"], optimizer: :sgd, learning_rate: 0.1}
      })
    end

    assert_raise ArgumentError, ~r/incomplete parameter group mapping/, fn ->
      Optimizer.init_grouped_state(params, %{
        g1: %{keys: ["a"], optimizer: :sgd, learning_rate: 0.1}
      })
    end
  end

  test "multi-optimizer step updates only assigned groups" do
    params = %{"a" => Nx.tensor([1.0]), "b" => Nx.tensor([10.0])}
    grads = %{"a" => Nx.tensor([1.0]), "b" => Nx.tensor([1.0])}

    model = model(params)

    model =
      ExBurn.Model.configure_param_groups(model, %{
        g1: %{keys: ["a"], optimizer: :sgd, learning_rate: 0.1},
        g2: %{keys: ["b"], optimizer: :sgd, learning_rate: 1.0}
      })

    stepped = Optimizer.step(model, grads)
    [a] = Nx.to_flat_list(stepped.params["a"])
    [b] = Nx.to_flat_list(stepped.params["b"])
    assert_in_delta a, 0.9, 1.0e-5
    assert_in_delta b, 9.0, 1.0e-5
  end
end

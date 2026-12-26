defmodule ExBurn.ModelTrainingInternalTest do
  use ExUnit.Case, async: true

  test "model loss module computes mse" do
    pred = Nx.tensor([1.0, 2.0])
    target = Nx.tensor([1.0, 2.0])
    assert {:ok, loss} = ExBurn.Model.Loss.compute(:mse, pred, target)
    assert Nx.to_number(loss) == 0.0
  end

  test "training schedule module updates learning rate" do
    model = %ExBurn.Model{optimizer_state: %{learning_rate: 0.1}}
    updated = ExBurn.Training.Schedule.apply(model, {:exponential, 0.1, 0.5}, 2, 10)
    assert_in_delta updated.optimizer_state.learning_rate, 0.05, 1.0e-8
  end

  test "training optimizer module performs sgd step" do
    model = %ExBurn.Model{
      optimizer: :sgd,
      params: %{w: Nx.tensor([1.0])},
      optimizer_state: %{
        learning_rate: 0.1,
        momentum: 0.0,
        velocity: %{w: Nx.tensor([0.0])},
        nesterov: false
      }
    }

    grads = %{w: Nx.tensor([2.0])}
    updated = ExBurn.Training.Optimizer.step(model, grads)
    assert_in_delta Nx.to_number(updated.params.w[0]), 0.8, 1.0e-6
  end
end

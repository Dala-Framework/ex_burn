defmodule ExBurn.ExtendedOpsTest do
  use ExUnit.Case

  alias ExBurn.BurnBridge

  test "hypot works" do
    a = BurnBridge.from_nx(Nx.tensor([3.0, 5.0]))
    b = BurnBridge.from_nx(Nx.tensor([4.0, 12.0]))
    out = BurnBridge.hypot(a, b) |> BurnBridge.to_nx() |> Nx.to_flat_list()
    assert_in_delta Enum.at(out, 0), 5.0, 1.0e-4
    assert_in_delta Enum.at(out, 1), 13.0, 1.0e-4
  end

  test "activations work" do
    x = BurnBridge.from_nx(Nx.tensor([-1.0, 0.0, 1.0]))

    for {fun, _} <- [
          {&BurnBridge.silu/1, :silu},
          {&BurnBridge.mish/1, :mish},
          {&BurnBridge.log_sigmoid/1, :log_sigmoid}
        ] do
      out = fun.(x) |> BurnBridge.to_nx() |> Nx.to_flat_list()
      assert length(out) == 3
      assert Enum.all?(out, &is_float/1)
    end
  end

  test "hard_tanh and threshold work" do
    x = BurnBridge.from_nx(Nx.tensor([-2.0, 0.5, 2.0]))
    ht = BurnBridge.hard_tanh(x, -1.0, 1.0) |> BurnBridge.to_nx() |> Nx.to_flat_list()
    assert ht == [-1.0, 0.5, 1.0]

    th = BurnBridge.threshold(x, 0.0, -9.0) |> BurnBridge.to_nx() |> Nx.to_flat_list()
    assert th == [-9.0, 0.5, 2.0]
  end
end

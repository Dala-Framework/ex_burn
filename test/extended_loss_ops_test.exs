defmodule ExBurn.ExtendedLossOpsTest do
  use ExUnit.Case
  alias ExBurn.BurnBridge

  test "cosine_similarity returns expected shape/value" do
    a = BurnBridge.from_nx(Nx.tensor([[1.0, 0.0], [0.0, 1.0]]))
    b = BurnBridge.from_nx(Nx.tensor([[1.0, 0.0], [1.0, 0.0]]))
    out = BurnBridge.cosine_similarity(a, b) |> BurnBridge.to_nx() |> Nx.to_flat_list()
    assert_in_delta Enum.at(out, 0), 1.0, 1.0e-4
    assert_in_delta Enum.at(out, 1), 0.0, 1.0e-4
  end

  test "pairwise_distance and triplet_margin_loss run" do
    a = BurnBridge.from_nx(Nx.tensor([[1.0, 0.0], [1.0, 0.0]]))
    b = BurnBridge.from_nx(Nx.tensor([[1.0, 0.0], [0.0, 1.0]]))
    c = BurnBridge.from_nx(Nx.tensor([[0.0, 1.0], [0.0, 1.0]]))
    d = BurnBridge.pairwise_distance(a, c) |> BurnBridge.to_nx() |> Nx.to_flat_list()
    assert Enum.all?(d, fn v -> v > 0 end)

    loss =
      BurnBridge.triplet_margin_loss(a, b, c) |> BurnBridge.to_nx() |> Nx.to_flat_list() |> hd()

    assert is_float(loss)
  end
end

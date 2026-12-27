defmodule ExBurn.LoraTest do
  use ExUnit.Case

  test "validates config and applies adapter params" do
    params = %{"dense.weight" => Nx.broadcast(0.0, {4, 3})}
    {:ok, cfg} = ExBurn.Lora.new(rank: 2, alpha: 4.0, target_keys: ["dense.weight"])
    {:ok, out} = ExBurn.Lora.apply_adapters(params, cfg)
    assert Map.has_key?(out, "dense.weight.lora_a")
    assert Map.has_key?(out, "dense.weight.lora_b")
  end

  test "rejects invalid config and unsupported qlora" do
    assert {:error, _} = ExBurn.Lora.new(rank: 0)
    assert {:error, msg} = ExBurn.Lora.new(rank: 2, qlora: true)
    assert msg =~ "not supported"
  end
end

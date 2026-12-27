defmodule ExBurn.NxLinAlgTest do
  use ExUnit.Case, async: false

  @moduletag :nif

  describe "supported Nx.LinAlg operations" do
    test "computes vector L1 norm on ExBurn backend" do
      t = Nx.tensor([-3.0, 4.0], backend: ExBurn.Backend)

      result = Nx.LinAlg.norm(t, ord: 1)

      assert_in_delta Nx.to_number(result), 7.0, 1.0e-4
    end

    test "computes matrix multiplication through Nx.LinAlg-compatible dot path on ExBurn backend" do
      a = Nx.tensor([[1.0, 2.0], [3.0, 4.0]], backend: ExBurn.Backend)
      b = Nx.tensor([[5.0, 6.0], [7.0, 8.0]], backend: ExBurn.Backend)

      result = Nx.dot(a, b)

      assert Nx.to_flat_list(result) == [19.0, 22.0, 43.0, 50.0]
    end

    test "computes vector L1 norm through ExBurn defn compiler" do
      t = Nx.tensor([-3.0, 4.0], backend: ExBurn.Backend)
      fun = fn x -> Nx.LinAlg.norm(x, ord: 1) end

      result = Nx.Defn.jit_apply(fun, [t], compiler: ExBurn.Defn.Compiler)

      assert_in_delta Nx.to_number(result), 7.0, 1.0e-4
    end
  end

  describe "unsupported Nx.LinAlg boundaries" do
    test "triangular_solve raises explicit ExBurn.Error" do
      a = Nx.tensor([[1.0, 0.0], [2.0, 1.0]], backend: ExBurn.Backend)
      b = Nx.tensor([[1.0], [2.0]], backend: ExBurn.Backend)

      assert_raise ExBurn.Error, ~r/triangular_solve/, fn ->
        Nx.LinAlg.triangular_solve(a, b)
      end
    end
  end
end

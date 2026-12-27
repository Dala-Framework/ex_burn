defmodule ExBurn.RuntimeApiTest do
  use ExUnit.Case

  describe "top-level runtime convenience API" do
    @tag :nif
    test "runtime_info delegates to CubeclBridge" do
      assert ExBurn.runtime_info() == ExBurn.CubeclBridge.runtime_info()
    end

    @tag :nif
    test "select_runtime delegates to CubeclBridge" do
      assert ExBurn.select_runtime(:cpu) == ExBurn.CubeclBridge.select_runtime(:cpu)
    end

    @tag :nif
    test "select_runtime passes through errors" do
      result = ExBurn.select_runtime(:definitely_not_a_runtime)
      assert result == ExBurn.CubeclBridge.select_runtime(:definitely_not_a_runtime)
      assert match?({:error, _}, result)
    end
  end
end

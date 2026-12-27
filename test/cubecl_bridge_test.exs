defmodule ExBurn.CubeclBridgeTest do
  use ExUnit.Case

  describe "availability" do
    test "available? returns runtime responsiveness boolean" do
      assert is_boolean(ExBurn.CubeclBridge.available?())
    end

    test "available? reflects ExCubecl runtime responsiveness" do
      assert ExBurn.CubeclBridge.available?() == ExCubecl.available?()
    end

    test "cuda_available? reflects runtime responsiveness (option B)" do
      assert ExBurn.CubeclBridge.cuda_available?() == ExBurn.CubeclBridge.available?()
    end

    test "available_backends returns a list" do
      assert is_list(ExBurn.CubeclBridge.available_backends())
    end
  end

  describe "runtime" do
    @tag :nif
    test "runtime_info returns active runtime information" do
      case ExBurn.CubeclBridge.runtime_info() do
        {:ok, info} ->
          assert is_map(info)
          assert Map.has_key?(info, :runtime) or Map.has_key?(info, "runtime")

        {:error, reason} ->
          assert is_binary(reason)
      end
    end

    @tag :nif
    test "select_runtime selects cpu runtime" do
      assert {:ok, selected} = ExBurn.CubeclBridge.select_runtime(:cpu)
      assert selected == "cpu" or selected == :cpu
    end

    @tag :nif
    test "select_runtime returns error for unsupported runtime" do
      assert {:error, reason} = ExBurn.CubeclBridge.select_runtime(:definitely_not_a_runtime)
      assert is_binary(reason)
    end
  end

  describe "initialization" do
    @tag :nif
    test "init selects requested runtime and returns context" do
      assert {:ok, ctx} = ExBurn.CubeclBridge.init(:cpu)
      assert is_reference(ctx)
    end

    @tag :nif
    test "init returns error for unsupported backend/runtime" do
      assert {:error, reason} = ExBurn.CubeclBridge.init(:definitely_not_a_runtime)
      assert is_binary(reason)
    end
  end

  describe "device info" do
    @tag :nif
    test "device_capabilities returns a map with runtime info when available" do
      caps = ExBurn.CubeclBridge.device_capabilities(make_ref())
      assert is_map(caps)
      assert Map.has_key?(caps, :supports_f32)
      # runtime info may be merged when available
      if ExBurn.CubeclBridge.available?() do
        assert Map.has_key?(caps, :runtime) or Map.has_key?(caps, "runtime") or
                 Map.has_key?(caps, :device_name)
      end
    end

    test "version returns a string" do
      assert is_binary(ExBurn.CubeclBridge.version())
    end
  end

  describe "kernel enumeration" do
    test "kernels returns ok or error tuple" do
      result = ExBurn.CubeclBridge.kernels()
      assert match?({:ok, [_ | _]}, result) or match?({:error, _}, result)
    end

    test "supported_dtypes returns a list" do
      dtypes = ExBurn.CubeclBridge.supported_dtypes()
      assert is_list(dtypes)
    end
  end
end

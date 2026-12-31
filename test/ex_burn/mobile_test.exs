defmodule ExBurn.MobileTest do
  use ExUnit.Case, async: true

  describe "platform_from/3 and arch_from/1 (pure detection)" do
    test "detects iOS arm64" do
      assert ExBurn.Mobile.arch_from("aarch64-apple-ios") == :aarch64
      assert ExBurn.Mobile.platform_from("aarch64-apple-ios", {:unix, :darwin}, %{}) == :ios
    end

    test "detects Android arm64 from triple tokens" do
      assert ExBurn.Mobile.arch_from("aarch64-linux-android") == :aarch64

      assert ExBurn.Mobile.platform_from("aarch64-linux-android", {:unix, :linux}, %{}) ==
               :android
    end

    test "detects Android arm64 from Android environment markers" do
      env = %{"ANDROID_ROOT" => "/system", "ANDROID_DATA" => "/data"}

      assert ExBurn.Mobile.platform_from("aarch64-unknown-linux-gnu", {:unix, :linux}, env) ==
               :android
    end

    test "detects desktop macOS and Linux" do
      assert ExBurn.Mobile.platform_from("aarch64-apple-darwin", {:unix, :darwin}, %{}) ==
               :desktop

      assert ExBurn.Mobile.arch_from("aarch64-apple-darwin") == :aarch64

      assert ExBurn.Mobile.platform_from("x86_64-unknown-linux-gnu", {:unix, :linux}, %{}) ==
               :desktop

      assert ExBurn.Mobile.arch_from("x86_64-unknown-linux-gnu") == :x86_64
    end

    test "handles unknown architecture without raising" do
      assert ExBurn.Mobile.arch_from("riscv64-unknown-linux-gnu") == :other
      assert ExBurn.Mobile.arch_from("mips-unknown-linux-gnu") == :other
    end

    test "handles unknown platform without raising" do
      assert ExBurn.Mobile.platform_from("aarch64-unknown-none", {:unix, :unknown}, %{}) ==
               :other
    end
  end

  describe "target_triple_from/3 (pure resolution)" do
    test "resolves iOS arm64" do
      assert ExBurn.Mobile.target_triple_from("aarch64-apple-ios", {:unix, :darwin}, %{}) ==
               {:ok, "aarch64-apple-ios"}
    end

    test "resolves Android arm64" do
      assert ExBurn.Mobile.target_triple_from("aarch64-linux-android", {:unix, :linux}, %{}) ==
               {:ok, "aarch64-linux-android"}
    end

    test "resolves Android arm64 from environment markers" do
      env = %{"ANDROID_ROOT" => "/system"}

      assert ExBurn.Mobile.target_triple_from("aarch64-unknown-linux-gnu", {:unix, :linux}, env) ==
               {:ok, "aarch64-linux-android"}
    end

    test "resolves desktop targets" do
      assert ExBurn.Mobile.target_triple_from("aarch64-apple-darwin", {:unix, :darwin}, %{}) ==
               {:ok, "aarch64-apple-darwin"}

      assert ExBurn.Mobile.target_triple_from("x86_64-unknown-linux-gnu", {:unix, :linux}, %{}) ==
               {:ok, "x86_64-unknown-linux-gnu"}
    end

    test "returns structured error for unsupported architecture or platform" do
      assert {:error, %ExBurn.Error{} = error} =
               ExBurn.Mobile.target_triple_from("riscv64-unknown-linux-gnu", {:unix, :linux}, %{})

      assert error.op == :target_triple
      assert error.reason =~ "Unsupported"

      assert {:error, %ExBurn.Error{}} =
               ExBurn.Mobile.target_triple_from("aarch64-unknown-none", {:unix, :unknown}, %{})
    end
  end

  describe "capabilities/0, serving_options/0, and diagnostics/0" do
    test "reports f32-only storage and value-rounding quantization" do
      capabilities = ExBurn.Mobile.capabilities()

      assert capabilities.storage_dtypes == [:f32]
      assert capabilities.reduced_precision_storage? == false
      assert capabilities.quantization == :value_rounding_only
    end

    test "reports mobile serving defaults" do
      assert ExBurn.Mobile.serving_options() == [
               batch_size: 8,
               batch_timeout: 50,
               partitions: 1,
               padding: false
             ]
    end

    test "returns diagnostics with required keys without raising" do
      diagnostics = ExBurn.Mobile.diagnostics()

      assert diagnostics.platform in [:ios, :android, :desktop, :other]
      assert diagnostics.arch in [:aarch64, :x86_64, :x86, :arm, :other]
      assert is_boolean(diagnostics.nif_loaded?)
      assert is_boolean(diagnostics.mobile?)
      assert is_map(diagnostics.capabilities)
      assert is_list(diagnostics.serving_options)
      assert Map.has_key?(diagnostics, :target)
      assert Map.has_key?(diagnostics, :target_error)
      assert Map.has_key?(diagnostics, :device_info)
      assert Map.has_key?(diagnostics, :nif_source)
      assert Map.has_key?(diagnostics, :nif_path)
      assert Map.has_key?(diagnostics, :nif_error)

      if diagnostics.nif_loaded? do
        assert is_map(diagnostics.device_info)
        assert Map.has_key?(diagnostics.device_info, :backend)
      else
        assert is_nil(diagnostics.device_info)
      end
    end
  end

  describe "target overrides" do
    test "resolve_target_override/2 prefers env over app config" do
      assert ExBurn.Mobile.resolve_target_override(
               "aarch64-apple-ios",
               "aarch64-linux-android"
             ) == {:ok, "aarch64-apple-ios"}
    end

    test "resolve_target_override/2 uses app config when env is empty" do
      assert ExBurn.Mobile.resolve_target_override(nil, "aarch64-linux-android") ==
               {:ok, "aarch64-linux-android"}

      assert ExBurn.Mobile.resolve_target_override("", "aarch64-linux-android") ==
               {:ok, "aarch64-linux-android"}
    end

    test "resolve_target_override/2 returns :none when neither is set" do
      assert ExBurn.Mobile.resolve_target_override(nil, nil) == :none
      assert ExBurn.Mobile.resolve_target_override("", "") == :none
    end

    test "parse_target/1 accepts canonical target triples" do
      assert {:ok, %{platform: :ios, arch: :aarch64, target: "aarch64-apple-ios"}} =
               ExBurn.Mobile.parse_target("aarch64-apple-ios")

      assert {:ok, %{platform: :android, arch: :aarch64, target: "aarch64-linux-android"}} =
               ExBurn.Mobile.parse_target("aarch64-linux-android")

      assert {:ok, %{platform: :desktop, arch: :x86_64}} =
               ExBurn.Mobile.parse_target("x86_64-unknown-linux-gnu")
    end

    test "parse_target/1 rejects unknown or malformed triples" do
      assert {:error, %ExBurn.Error{op: :target_triple}} =
               ExBurn.Mobile.parse_target("not-a-target")

      assert {:error, %ExBurn.Error{op: :target_triple}} =
               ExBurn.Mobile.parse_target("aarch64-unknown-unknown")
    end

    test "public target/platform/arch respect env and app config overrides" do
      previous_env = System.get_env("EX_BURN_TARGET")
      previous_config = Application.get_env(:ex_burn, :mobile_target)

      try do
        System.delete_env("EX_BURN_TARGET")
        Application.put_env(:ex_burn, :mobile_target, "aarch64-linux-android")

        assert ExBurn.Mobile.target_triple() == {:ok, "aarch64-linux-android"}
        assert ExBurn.Mobile.platform() == :android
        assert ExBurn.Mobile.arch() == :aarch64
        assert ExBurn.Mobile.mobile?() == true

        System.put_env("EX_BURN_TARGET", "aarch64-apple-ios")

        assert ExBurn.Mobile.target_triple() == {:ok, "aarch64-apple-ios"}
        assert ExBurn.Mobile.platform() == :ios
        assert ExBurn.Mobile.mobile?() == true
      after
        if previous_env,
          do: System.put_env("EX_BURN_TARGET", previous_env),
          else: System.delete_env("EX_BURN_TARGET")

        if previous_config do
          Application.put_env(:ex_burn, :mobile_target, previous_config)
        else
          Application.delete_env(:ex_burn, :mobile_target)
        end
      end
    end

    test "invalid override yields structured error from target_triple/0" do
      previous_env = System.get_env("EX_BURN_TARGET")
      previous_config = Application.get_env(:ex_burn, :mobile_target)

      try do
        Application.delete_env(:ex_burn, :mobile_target)
        System.put_env("EX_BURN_TARGET", "bogus-target")

        assert {:error, %ExBurn.Error{op: :target_triple}} = ExBurn.Mobile.target_triple()
      after
        if previous_env,
          do: System.put_env("EX_BURN_TARGET", previous_env),
          else: System.delete_env("EX_BURN_TARGET")

        if previous_config do
          Application.put_env(:ex_burn, :mobile_target, previous_config)
        else
          Application.delete_env(:ex_burn, :mobile_target)
        end
      end
    end
  end
end

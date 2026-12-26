defmodule ExBurn.Training.Optimizer do
  @moduledoc false

  alias ExBurn.Model

  @spec step(Model.t(), map()) :: Model.t()
  def step(%Model{optimizer: :adam, optimizer_state: state, params: params} = model, grads) do
    t = state.t + 1
    lr = state.learning_rate
    beta1 = state.beta1
    beta2 = state.beta2
    epsilon = state.epsilon

    {new_m, new_v, new_params} =
      Enum.reduce(params, {state.m, state.v, %{}}, fn {key, param}, {m_acc, v_acc, p_acc} ->
        grad = Map.get(grads, key, Nx.broadcast(Nx.tensor(0.0), Nx.shape(param)))
        m_t = Nx.add(Nx.multiply(beta1, Map.get(m_acc, key)), Nx.multiply(1.0 - beta1, grad))

        v_t =
          Nx.add(
            Nx.multiply(beta2, Map.get(v_acc, key)),
            Nx.multiply(1.0 - beta2, Nx.multiply(grad, grad))
          )

        m_hat = Nx.divide(m_t, 1.0 - :math.pow(beta1, t))
        v_hat = Nx.divide(v_t, 1.0 - :math.pow(beta2, t))
        update = Nx.divide(m_hat, Nx.add(Nx.sqrt(v_hat), epsilon))
        new_param = Nx.subtract(param, Nx.multiply(lr, update))
        {Map.put(m_acc, key, m_t), Map.put(v_acc, key, v_t), Map.put(p_acc, key, new_param)}
      end)

    %{model | params: new_params, optimizer_state: %{state | m: new_m, v: new_v, t: t}}
  end

  def step(%Model{optimizer: :sgd, optimizer_state: state, params: params} = model, grads) do
    lr = state.learning_rate
    momentum = state.momentum
    nesterov = Map.get(state, :nesterov, false)

    {new_velocity, new_params} =
      Enum.reduce(params, {state.velocity, %{}}, fn {key, param}, {vel_acc, p_acc} ->
        grad = Map.get(grads, key, Nx.broadcast(Nx.tensor(0.0), Nx.shape(param)))
        v_t = Nx.add(Nx.multiply(momentum, Map.get(vel_acc, key)), grad)

        {update, stored_v} =
          if nesterov do
            {Nx.add(Nx.multiply(momentum, v_t), grad), v_t}
          else
            {v_t, v_t}
          end

        new_param = Nx.subtract(param, Nx.multiply(lr, update))
        {Map.put(vel_acc, key, stored_v), Map.put(p_acc, key, new_param)}
      end)

    %{model | params: new_params, optimizer_state: %{state | velocity: new_velocity}}
  end

  def step(%Model{optimizer: :rmsprop, optimizer_state: state, params: params} = model, grads) do
    lr = state.learning_rate
    decay = state.decay
    epsilon = state.epsilon

    {new_cache, new_params} =
      Enum.reduce(params, {state.cache, %{}}, fn {key, param}, {cache_acc, p_acc} ->
        grad = Map.get(grads, key, Nx.broadcast(Nx.tensor(0.0), Nx.shape(param)))

        cache_t =
          Nx.add(
            Nx.multiply(decay, Map.get(cache_acc, key)),
            Nx.multiply(1.0 - decay, Nx.multiply(grad, grad))
          )

        update = Nx.divide(grad, Nx.add(Nx.sqrt(cache_t), epsilon))
        new_param = Nx.subtract(param, Nx.multiply(lr, update))
        {Map.put(cache_acc, key, cache_t), Map.put(p_acc, key, new_param)}
      end)

    %{model | params: new_params, optimizer_state: %{state | cache: new_cache}}
  end

  def step(%Model{} = model, _grads), do: model
end

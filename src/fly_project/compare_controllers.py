import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import control


class QuadrotorPayloadSim:
    def __init__(self):
        self.M, self.m, self.l, self.I, self.g = 1.5, 1.0, 3.0, 0.015, 9.81

    def nonlinear_dynamics(self, t, state, u, wind_on=True):
        x, x_dot, z, z_dot, theta, theta_dot, alpha, alpha_dot = state
        u1, u2 = u
        wind = 2.5 if (wind_on and 6.0 < t < 9.0) else 0.0

        mass_matrix = np.array([
            [self.M + self.m, 0.0, self.m * self.l * np.cos(alpha)],
            [0.0, self.M + self.m, self.m * self.l * np.sin(alpha)],
            [np.cos(alpha), np.sin(alpha), self.l],
        ])
        rhs = np.array([
            u1 * np.sin(theta) + self.m * self.l * (alpha_dot**2) * np.sin(alpha) + wind,
            u1 * np.cos(theta) - self.m * self.l * (alpha_dot**2) * np.cos(alpha) - (self.M + self.m) * self.g,
            -self.g * np.sin(alpha),
        ])
        acceleration = np.linalg.solve(mass_matrix, rhs)
        return [x_dot, acceleration[0], z_dot, acceleration[1], theta_dot, u2 / self.I, alpha_dot, acceleration[2]]


def get_lqr_gain(sim):
    a_matrix = np.zeros((8, 8))
    a_matrix[0, 1] = 1.0
    a_matrix[1, 4] = (sim.M + sim.m) * sim.g / sim.M
    a_matrix[1, 6] = sim.m * sim.g / sim.M
    a_matrix[2, 3] = 1.0
    a_matrix[4, 5] = 1.0
    a_matrix[6, 7] = 1.0
    a_matrix[7, 4] = -(sim.M + sim.m) * sim.g / (sim.M * sim.l)
    a_matrix[7, 6] = -(sim.M + sim.m) * sim.g / (sim.M * sim.l)

    b_matrix = np.zeros((8, 2))
    b_matrix[3, 0] = 1.0 / (sim.M + sim.m)
    b_matrix[5, 1] = 1.0 / sim.I

    q_matrix = np.diag([5.0, 2.0, 10.0, 5.0, 30.0, 2.0, 50.0, 5.0])
    r_matrix = np.diag([0.1, 10.0])
    gain, _, _ = control.lqr(a_matrix, b_matrix, q_matrix, r_matrix)
    return gain


def generate_reference(t):
    tau = np.clip(t / 12.0, 0.0, 1.0)
    tx = 30 * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
    tvx = (30 / 12.0) * (30 * tau**2 - 60 * tau**3 + 30 * tau**4)
    tax = (30 / 144.0) * (60 * tau - 180 * tau**2 + 120 * tau**3)
    return np.array([tx, tvx, 10.0, 0.0, tax / 9.81, 0.0, -tax / 9.81, 0.0])


def run_simulation(sim, controller_type='LQR'):
    t_eval = np.arange(0, 20, 0.02)
    state = np.array([0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    history = []

    noise_std = np.array([0.02, 0.05, 0.02, 0.05, 0.008, 0.02, 0.008, 0.02])
    filtered_state = state.copy()
    alpha_filter = np.array([0.4, 0.4, 0.4, 0.4, 0.95, 0.95, 0.8, 0.8])
    previous_input = np.array([(sim.M + sim.m) * sim.g, 0.0])
    lqr_gain = get_lqr_gain(sim)

    for t in t_eval:
        target = generate_reference(t)
        noisy_state = state + np.random.normal(0.0, noise_std)
        filtered_state = alpha_filter * noisy_state + (1 - alpha_filter) * filtered_state

        if controller_type == 'LQR':
            raw_input = np.array([(sim.M + sim.m) * sim.g, 0.0]) - lqr_gain @ (filtered_state - target)
        else:
            sliding_z = (filtered_state[3] - target[3]) + 2.0 * (filtered_state[2] - target[2])
            raw_input = [(sim.M + sim.m) * (sim.g - 2.0 * filtered_state[3] - 10.0 * np.tanh(sliding_z / 0.1)), 0.0]
            sliding_x = 0.8 * (filtered_state[0] - target[0]) + (filtered_state[1] - target[1])
            raw_input[1] = -1.5 * np.tanh(sliding_x / 0.2) - 0.5 * filtered_state[5] - 0.3 * filtered_state[6]

        raw_input[0] = np.clip(raw_input[0], 0.0, 50.0)
        raw_input[1] = np.clip(raw_input[1], -0.2, 0.2)
        control_input = 0.2 * np.array(raw_input) + 0.8 * previous_input
        previous_input = control_input

        history.append(state.copy())
        solution = solve_ivp(sim.nonlinear_dynamics, [t, t + 0.02], state, args=(control_input,), method='RK45')
        state = solution.y[:, -1]

    return t_eval, np.array(history)


def plot_comparison(t_eval, data_lqr, data_smc):
    figure, axes = plt.subplots(3, 1, figsize=(10, 12))
    reference = [30 * (10 * (ti / 12) ** 3 - 15 * (ti / 12) ** 4 + 6 * (ti / 12) ** 5) if ti < 12 else 30 for ti in t_eval]

    axes[0].plot(t_eval, data_lqr[:, 0], 'g', label='LQR Strategy')
    axes[0].plot(t_eval, data_smc[:, 0], 'r--', label='SMC Strategy')
    axes[0].plot(t_eval, reference, 'k:', label='Ref')
    axes[0].axvspan(6, 9, color='gray', alpha=0.15, label='Wind')
    axes[0].set_ylabel('Position X (m)')
    axes[0].legend()
    axes[0].grid(True)
    axes[0].set_title('Control Strategy Comparison: LQR vs SMC')

    axes[1].plot(t_eval, np.rad2deg(data_lqr[:, 6]), 'g', label='LQR Alpha')
    axes[1].plot(t_eval, np.rad2deg(data_smc[:, 6]), 'r--', label='SMC Alpha')
    axes[1].axhline(15, color='r', linestyle=':')
    axes[1].axhline(-15, color='r', linestyle=':')
    axes[1].axhline(2, color='orange', linestyle=':')
    axes[1].axhline(-2, color='orange', linestyle=':')
    axes[1].set_ylabel('Swing Angle (deg)')
    axes[1].set_ylim(-20, 20)
    axes[1].grid(True)

    axes[2].plot(t_eval, np.rad2deg(data_lqr[:, 4]), 'g', label='LQR Theta')
    axes[2].plot(t_eval, np.rad2deg(data_smc[:, 4]), 'r--', label='SMC Theta')
    axes[2].set_ylabel('Pitch Angle (deg)')
    axes[2].set_xlabel('Time (s)')
    axes[2].grid(True)

    plt.tight_layout()
    return figure, axes


def main():
    sim = QuadrotorPayloadSim()
    t_eval, data_lqr = run_simulation(sim, 'LQR')
    _, data_smc = run_simulation(sim, 'SMC')
    plot_comparison(t_eval, data_lqr, data_smc)
    plt.show()


if __name__ == '__main__':
    main()
def expert_controller(state):
    ball_x = state[0]
    ball_y = state[1]
    velocity_x = state[2]
    velocity_y = state[3]
    target_x = state[4]
    target_y = state[5]

    kp = 10
    kd = 20

    error_x = target_x - ball_x
    error_y = target_y - ball_y

    force_x = kp * error_x - kd * velocity_x
    force_y = kp * error_y - kd * velocity_y

    return [force_x, force_y]

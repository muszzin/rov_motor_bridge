"""Launch file starting the standalone firmware simulator and ROS 2 bridge node."""

import os

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory('rov_motor_bridge')
    pkg_prefix = get_package_prefix('rov_motor_bridge')
    default_params = os.path.join(pkg_share, 'config', 'motor_params.yaml')
    firmware_sim_bin = os.path.join(pkg_prefix, 'lib', 'rov_motor_bridge', 'firmware_sim')

    params_file = LaunchConfiguration('params_file')
    thrust_curve = LaunchConfiguration('thrust_curve')
    noise_std_rpm = LaunchConfiguration('noise_std_rpm')

    # Standalone non-ROS firmware simulator launched as an external process
    # (uses ExecuteProcess so ROS-specific --ros-args flags are never passed to it).
    firmware_sim_proc = ExecuteProcess(
        cmd=[
            firmware_sim_bin,
            '--config', params_file,
            '--thrust-curve', thrust_curve,
            '--noise-std', noise_std_rpm,
        ],
        output='screen',
        name='motor_firmware_sim',
    )

    motor_bridge_node = Node(
        package='rov_motor_bridge',
        executable='motor_bridge_node',
        name='motor_bridge_node',
        output='screen',
        parameters=[params_file],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params,
            description='Path to motor_params.yaml configuration file.',
        ),
        DeclareLaunchArgument(
            'thrust_curve',
            default_value='linear',
            description='Thrust-to-RPM mapping curve: "linear" or "quadratic".',
        ),
        DeclareLaunchArgument(
            'noise_std_rpm',
            default_value='5.0',
            description='Gaussian tachometer noise standard deviation in RPM.',
        ),
        firmware_sim_proc,
        motor_bridge_node,
    ])

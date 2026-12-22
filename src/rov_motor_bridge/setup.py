from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'rov_motor_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools', 'PyYAML'],
    zip_safe=True,
    maintainer='ROV Engineering Candidate',
    maintainer_email='maintainer@example.com',
    description=(
        'Underwater ROV motor control firmware simulator and ROS 2 communication bridge.'
    ),
    license='Apache-2.0',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'firmware_sim = rov_motor_bridge.firmware_sim:main',
            'motor_bridge_node = rov_motor_bridge.ros2_bridge_node:main',
            'live_rov_sim = rov_motor_bridge.live_rov_sim:main',
            'rov_3d_sim = rov_motor_bridge.rov_3d_sim:main',
        ],
    },
)

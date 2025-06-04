from setuptools import setup


package_name = 'my_robot_sim'


setup(
    name=package_name,
    version='0.0.0',
    packages=['my_robot_sim', 'my_robot_sim.robot_sim'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zanoni',
    maintainer_email='zanoni@todo.todo',
    description='Simulação 2D com pygame e ROS2',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'robot_node = my_robot_sim.robot_sim.robot_node:main',
        ],
    },
)


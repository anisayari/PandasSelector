from setuptools import setup

setup(
    name='PandasSelector',
    author='Pawel Jankiewicz',
    author_email='p.jankiewicz@gmail.com',
    version='0.1',
    packages=['pandas_selector'],
    install_requires=['pandas>=1.0', 'scikit-learn'],
    license='Creative Commons Attribution-Noncommercial-Share Alike license',
    long_description=open('README.txt').read(),
    url="https://github.com/pjankiewicz/PandasSelector"
)

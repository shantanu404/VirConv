import os
import subprocess
from glob import glob

from setuptools import find_packages, setup

# Optional CUDA extension build (skip when torch or CUDA toolchain is unavailable)
try:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    _HAS_TORCH = True
except Exception:
    BuildExtension = None
    CUDAExtension = None
    _HAS_TORCH = False


def get_version():
    base = '0.3.0'
    # Prefer git if available
    if os.path.exists('.git'):
        cmd_out = subprocess.run(['git', 'rev-parse', 'HEAD'], stdout=subprocess.PIPE)
        git_commit_number = cmd_out.stdout.decode('utf-8')[:7]
        return f'{base}+{git_commit_number}'

    # Fallback to existing version.py (for builds from sdist where .git is absent)
    version_file = os.path.join('pcdet', 'version.py')
    if os.path.exists(version_file):
        import importlib.util
        spec = importlib.util.spec_from_file_location('pcdet_version', version_file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if getattr(mod, '__version__', None):
            return mod.__version__

    # Last resort
    return f'{base}+0'


def make_cuda_ext(name, module, sources):
    if CUDAExtension is None:
        return None
    cuda_ext = CUDAExtension(
        name='%s.%s' % (module, name),
        sources=[os.path.join(*module.split('.'), src) for src in sources]
    )
    return cuda_ext


def write_version_to_file(version, target_file):
    with open(target_file, 'w') as f:
        print('__version__ = "%s"' % version, file=f)


if __name__ == '__main__':
    version = get_version()
    write_version_to_file(version, 'pcdet/version.py')

    skip_cuda = os.environ.get('SKIP_CUDA_BUILD', '').lower() in ('1', 'true', 'yes')

    ext_modules = []
    if not skip_cuda and _HAS_TORCH:
        maybe_exts = [
            make_cuda_ext(
                name='votr_ops_cuda',
                module='pcdet.ops.votr_ops',
                sources=[
                    'src/votr_api.cpp',
                    'src/build_mapping.cpp',
                    'src/build_mapping_gpu.cu',
                    'src/build_attention_indices.cpp',
                    'src/build_attention_indices_gpu.cu',
                    'src/group_features.cpp',
                    'src/group_features_gpu.cu',
                ],
            ),
            make_cuda_ext(
                name='iou3d_nms_cuda',
                module='pcdet.ops.iou3d_nms',
                sources=[
                    'src/iou3d_cpu.cpp',
                    'src/iou3d_nms_api.cpp',
                    'src/iou3d_nms.cpp',
                    'src/iou3d_nms_kernel.cu',
                ]
            ),
            make_cuda_ext(
                name='roiaware_pool3d_cuda',
                module='pcdet.ops.roiaware_pool3d',
                sources=[
                    'src/roiaware_pool3d.cpp',
                    'src/roiaware_pool3d_kernel.cu',
                ]
            ),
            make_cuda_ext(
                name='roipoint_pool3d_cuda',
                module='pcdet.ops.roipoint_pool3d',
                sources=[
                    'src/roipoint_pool3d.cpp',
                    'src/roipoint_pool3d_kernel.cu',
                ]
            ),
            make_cuda_ext(
                name='pointnet2_stack_cuda',
                module='pcdet.ops.pointnet2.pointnet2_stack',
                sources=[
                    'src/pointnet2_api.cpp',
                    'src/ball_query.cpp',
                    'src/ball_query_gpu.cu',
                    'src/group_points.cpp',
                    'src/group_points_gpu.cu',
                    'src/sampling.cpp',
                    'src/sampling_gpu.cu',
                    'src/interpolate.cpp',
                    'src/interpolate_gpu.cu',
                    'src/voxel_query.cpp',
                    'src/voxel_query_gpu.cu',
                    'src/ball_query_deform.cpp',
                    'src/ball_query_deform_gpu.cu',
                    'src/vector_pool.cpp',
                    'src/vector_pool_gpu.cu'
                ],
            ),
            make_cuda_ext(
                name='pointnet2_batch_cuda',
                module='pcdet.ops.pointnet2.pointnet2_batch',
                sources=[
                    'src/pointnet2_api.cpp',
                    'src/ball_query.cpp',
                    'src/ball_query_gpu.cu',
                    'src/group_points.cpp',
                    'src/group_points_gpu.cu',
                    'src/interpolate.cpp',
                    'src/interpolate_gpu.cu',
                    'src/sampling.cpp',
                    'src/sampling_gpu.cu',

                ],
            ),
        ]
        ext_modules = [ext for ext in maybe_exts if ext is not None]

    setup(
        name='pcdet',
        version=version,
        description='OpenPCDet is a general codebase for 3D object detection from point cloud',
        install_requires=[
            'numpy',
            'torch>=1.1',
            'spconv',
            'numba',
            'tensorboardX',
            'easydict',
            'pyyaml'
        ],
        author='Shaoshuai Shi',
        author_email='shaoshuaics@gmail.com',
        license='Apache License 2.0',
        packages=find_packages(exclude=['data', 'output']),
        include_package_data=True,
        package_data={
            'tools': ['cfgs/**/*.yaml'],
        },
        entry_points={
            'console_scripts': [
                'virconv-infer=tools.infer_single:main',
            ],
        },
        cmdclass={'build_ext': BuildExtension} if ext_modules and BuildExtension else {},
        ext_modules=ext_modules,
    )

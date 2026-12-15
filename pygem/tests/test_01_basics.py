import pygem


def test_module_all():
    # each module lists its public names in __all__ (#70), and `from module import *` gives exactly those
    import importlib

    modules = [
        'pygem.class_climate',
        'pygem.gcmbiasadj',
        'pygem.glacierdynamics',
        'pygem.massbalance',
        'pygem.mcmc',
        'pygem.oggm_compat',
        'pygem.output',
        'pygem.plot.graphics',
        'pygem.pygem_modelsetup',
        'pygem.setup.config',
        'pygem.shop.debris',
        'pygem.shop.elevchange1d',
        'pygem.shop.elevchange2d',
        'pygem.shop.icethickness',
        'pygem.shop.loso25icebridge',
        'pygem.shop.mbdata',
        'pygem.shop.meltextent_and_snowline_1d',
        'pygem.utils._funcs',
        'pygem.utils._funcs_selectglaciers',
        'pygem.utils.stats',
    ]
    for module in modules:
        mod = importlib.import_module(module)
        assert getattr(mod, '__all__', None), f'{module} has no __all__'
        namespace = {}
        exec(f'from {module} import *', namespace)
        assert sorted(set(namespace) - {'__builtins__'}) == sorted(mod.__all__), module


def test_version_string():
    # simple test to check that the verion number is available
    assert type(pygem.__version__) == str

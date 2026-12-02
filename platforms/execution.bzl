def _execution_platform(ctx):
    properties = {"OSFamily": "linux"}
    if ctx.attrs.remote or ctx.attrs.cache:
        if not ctx.attrs.toolchain:
            fail("Run scripts/buck2/configure to select a Portia worker closure.")
        properties["toolchain"] = ctx.attrs.toolchain
    configuration = ctx.attrs.host[PlatformInfo].configuration
    platform = ExecutionPlatformInfo(
        label = ctx.label.raw_target(),
        configuration = configuration,
        executor_config = CommandExecutorConfig(
            local_enabled = ctx.attrs.local,
            remote_enabled = ctx.attrs.remote,
            remote_cache_enabled = ctx.attrs.cache,
            allow_cache_uploads = ctx.attrs.cache,
            remote_execution_properties = properties,
            remote_execution_use_case = "buck2-default",
            remote_output_paths = "output_paths",
        ),
    )
    return [
        DefaultInfo(),
        PlatformInfo(label = str(ctx.label.raw_target()), configuration = configuration),
        platform,
        ExecutionPlatformRegistrationInfo(platforms = [platform]),
    ]

portia_execution_platform = rule(
    impl = _execution_platform,
    attrs = {
        "cache": attrs.bool(),
        "host": attrs.dep(providers = [PlatformInfo]),
        "local": attrs.bool(),
        "remote": attrs.bool(),
        "toolchain": attrs.string(),
    },
)

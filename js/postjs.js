// API Adapter: Wrap new Emscripten API to match old three-usdz-loader expectations
// Old API: getUsdModule(moduleConfig, dependencyPath, maxMemory)
// New API: getUsdModule(moduleArg)

(function() {
    if (typeof getUsdModule !== 'undefined') {
        var originalGetUsdModule = getUsdModule;

        // Create wrapper that accepts old-style arguments
        getUsdModule = function(moduleConfig, dependencyPath, maxMemory) {
            // If called with new-style single object argument, pass through
            if (arguments.length === 1 && typeof moduleConfig === 'object' && !dependencyPath) {
                return originalGetUsdModule(moduleConfig);
            }

            // Convert old-style arguments to new-style moduleArg object
            var moduleArg = moduleConfig || {};

            // Handle dependencyPath for locateFile
            if (dependencyPath) {
                moduleArg.locateFile = function(path, scriptDirectory) {
                    return dependencyPath + path;
                };
            }

            // Handle maxMemory (note: MAXIMUM_MEMORY is set at compile time,
            // but we can set INITIAL_MEMORY if needed)
            if (maxMemory) {
                moduleArg.INITIAL_MEMORY = maxMemory;
            }

            return originalGetUsdModule(moduleArg);
        };
    }
})();

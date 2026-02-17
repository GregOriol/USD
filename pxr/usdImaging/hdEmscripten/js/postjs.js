// Compatibility shim: Expose Module.FS object for three-usdz-loader
// New Emscripten (4.x) exposes FS_createDataFile, FS_unlink etc. as flat
// functions on the Module instead of a nested FS object.
// three-usdz-loader expects Module.FS.createDataFile / Module.FS.unlink
if (!Module['FS'] && typeof Module['FS_createDataFile'] === 'function') {
    Module['FS'] = {
        createDataFile: function(parent, name, data, canRead, canWrite, canOwn) {
            return Module['FS_createDataFile'](parent, name, data, canRead, canWrite, canOwn);
        },
        unlink: function(path) {
            return Module['FS_unlink'](path);
        },
        createPath: function(parent, path, canRead, canWrite) {
            return Module['FS_createPath'](parent, path, canRead, canWrite);
        }
    };
}

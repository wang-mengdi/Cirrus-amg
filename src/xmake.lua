add_rules("mode.debug", "mode.release", "mode.releasedbg")
set_languages("c++17")

includes("../common/xmake.lua")

add_requires("eigen >=3.4.0")
add_requires("cuda", {system = true})
add_requires("polyscope", {version = "2.5.0"})
add_requireconfs("polyscope.glm", {override = true, version = "0.9.9+8"})


add_defines("FMT_UNICODE=0")


target("src")
    set_kind("static")
    set_values("cuda.rdc", false)
    add_headerfiles("*.h","../ext/*.h")
    if has_config("use_double") then
        add_files("*.cpp", "*.cu|FMParticles.cu|FlowMap.cu|MarkerParticles.cu")
    else
        add_files("*.cpp","*.cu")
    end
    add_includedirs(".", "../ext", {public=true})
    
    add_cugencodes("native")
    add_cuflags("--expt-extended-lambda", "--std=c++17", "-lineinfo", "--allow-unsupported-compiler", {force = true})


    add_packages("cuda", {public = true})
    add_packages("eigen", {public = true})
    add_packages("polyscope")
    add_deps("common")

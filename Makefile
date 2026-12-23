# Builds the engine and the tests on Linux with g++ or clang++. On Windows: scripts\build.cmd.
#
#   make                 AVX2 + BMI2/PEXT, for modern CPUs; on an ARM64 machine, ARCH=arm64
#   make ARCH=avx2       AVX2 without PEXT, for AMD Ryzen 1000 to 3000
#   make ARCH=portable   no special instructions
#   make ARCH=arm64      64-bit ARM, both Linux and Android
#   make test            builds and runs the tests
#   make STATIC=1        static binary, so that it works on other distributions
#
# Variables: CXX, EXE, EVALFILE (the network embedded in the executable) and CXXFLAGS, which is
# added to the optimization flags. After changing CXXFLAGS, run `make clean`.
# To build for another machine, HOSTCXX is this machine's compiler: embed_net runs here.

CXX ?= g++
HOSTCXX ?= $(CXX)
EXE ?= ayano
ARCH ?= $(if $(filter aarch64 arm64,$(shell uname -m)),arm64,native)
EVALFILE ?= nets/default.nnue
BUILD ?= build/linux-$(notdir $(CXX))-$(ARCH)

ifeq ($(ARCH),native)
  ARCH_FLAGS := -mavx2 -mbmi -mbmi2 -mpopcnt -mlzcnt -DAYANO_USE_PEXT
else ifeq ($(ARCH),avx2)
  ARCH_FLAGS := -mavx2 -mbmi -mbmi2 -mpopcnt -mlzcnt
else ifneq ($(filter portable arm64,$(ARCH)),)
  ARCH_FLAGS :=
else
  $(error ARCH must be native, avx2, portable or arm64)
endif

ALL_FLAGS := -std=c++20 -O3 -DNDEBUG -Wall -Wextra -ffp-contract=off -Isrc -Itests -pthread $(ARCH_FLAGS) \
             -DAYANO_HIDDEN=1024 -DAYANO_HAS_EMBEDDED_NET $(CXXFLAGS)
LINK_FLAGS := -pthread $(if $(STATIC),-static) $(LDFLAGS)

ENGINE_SOURCES := $(filter-out src/main.cpp,$(wildcard src/*.cpp src/*/*.cpp))
TEST_SOURCES := $(wildcard tests/*.cpp)
ENGINE_OBJECTS := $(ENGINE_SOURCES:%.cpp=$(BUILD)/%.o) $(BUILD)/embedded_net.o
TEST_OBJECTS := $(TEST_SOURCES:%.cpp=$(BUILD)/%.o)

$(EXE): $(ENGINE_OBJECTS) $(BUILD)/src/main.o
	$(CXX) $^ $(LINK_FLAGS) -o $@

test: $(BUILD)/$(EXE)_tests
	$(BUILD)/$(EXE)_tests

$(BUILD)/$(EXE)_tests: $(ENGINE_OBJECTS) $(TEST_OBJECTS)
	$(CXX) $^ $(LINK_FLAGS) -o $@

$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(ALL_FLAGS) -MMD -MP -c $< -o $@

$(BUILD)/embedded_net.o: $(BUILD)/embedded_net.cpp
	$(CXX) $(ALL_FLAGS) -MMD -MP -c $< -o $@

$(BUILD)/embed_net: tools/embed_net.cpp
	@mkdir -p $(dir $@)
	$(HOSTCXX) -std=c++20 -O1 $< -o $@

$(BUILD)/embedded_net.cpp: $(EVALFILE) $(BUILD)/embed_net
	$(BUILD)/embed_net $(EVALFILE) $@

clean:
	rm -rf build/linux-* $(EXE)

.PHONY: test clean
.DELETE_ON_ERROR:

-include $(ENGINE_OBJECTS:.o=.d) $(TEST_OBJECTS:.o=.d)

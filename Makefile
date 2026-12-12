CXX ?= c++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra

TARGET := libqcp.so
SOURCE := QCPsolver.cpp QCPsolver_api.cpp
HEADER := QCPsolver.h
INTERNAL_HEADER := QCPsolver_internal.h
SWIG ?= ~/SWIcvs/SWIG/swig
PYTHON ?= python3
PYTHON_MODULE = _qcp$(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
PYTHON_INCLUDES = $(shell $(PYTHON) -c 'import sysconfig; print("-I%s -I%s" % (sysconfig.get_path("include"), sysconfig.get_path("platinclude")))')

.PHONY: all python clean

all: $(TARGET)

$(TARGET): $(SOURCE) $(HEADER) $(INTERNAL_HEADER)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp -fPIC -shared $(LDFLAGS) -o $@ $(SOURCE) $(LDLIBS)

python: qcp.py $(PYTHON_MODULE)

qcp_wrap.cxx: qcp.i $(HEADER)
	$(SWIG) -c++ -python -outdir . -o $@ $<

qcp.py: qcp_wrap.cxx
	@test -f $@ || $(SWIG) -c++ -python -outdir . -o qcp_wrap.cxx qcp.i

$(PYTHON_MODULE): $(SOURCE) $(HEADER) $(INTERNAL_HEADER) qcp_wrap.cxx
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -shared $(PYTHON_INCLUDES) -I. $(LDFLAGS) -o $@ $(SOURCE) qcp_wrap.cxx $(LDLIBS)

clean:
	rm -f $(TARGET) qcp.py qcp_wrap.cxx _qcp*.so

# A design with four of the macros for OpenROAD-flow-scripts, see README.md.
HERE := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))

export PLATFORM        = asap7
export DESIGN_NAME     = ram128x16
export DESIGN_NICKNAME = ram128x16
export VERILOG_FILES   = $(HERE)/ram128x16.v
export SDC_FILE        = $(HERE)/constraint.sdc

# The platform's corners: BC is its default, TC and WC can be chosen instead
export CORNER         ?= BC
RAM_CORNER_BC          = FF_0P77V_0C
RAM_CORNER_TC          = TT_0P7V_25C
RAM_CORNER_WC          = SS_0P63V_100C

# Where `asram macro` has put the macro, and its name
export VIEWS          ?= $(HERE)/../../build
export RAM            ?= asram_64x8
export RAM_LEF        ?= $(VIEWS)/$(RAM).lef
export RAM_LIB        ?= $(VIEWS)/$(RAM)_$(RAM_CORNER_$(CORNER))_sim.lib
export RAM_GDS        ?= $(VIEWS)/$(RAM).gds
export VERILOG_DEFINES = -D RAM=$(RAM)
export ADDITIONAL_LEFS = $(RAM_LEF)
export ADDITIONAL_LIBS = $(RAM_LIB)
export ADDITIONAL_GDS  = $(RAM_GDS)

export CLOCK_PERIOD_PS ?= 600
export CORE_UTILIZATION ?= 28
export CORE_MARGIN      = 1
export MACRO_PLACE_HALO = 2 2

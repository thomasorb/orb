#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: err.py

"""Exceptions raised by ORB"""

## Copyright (c) 2010-2020 Thomas Martin <thomas.martin.1@ulaval.ca>
## 
## This file is part of ORB
##
## ORB is free software: you can redistribute it and/or modify it
## under the terms of the GNU General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## ORB is distributed in the hope that it will be useful, but WITHOUT
## ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
## or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public
## License for more details.
##
## You should have received a copy of the GNU General Public License
## along with ORB.  If not, see <http://www.gnu.org/licenses/>.

class ORBError(RuntimeError):
    """Base class of all the exceptions raised by ORB"""
    pass

class FitInputError(ORBError):
    """Bad input parameters passed to a fit"""
    pass

class FitInitError(ORBError) :
    """The initialization of a fit failed"""
    pass

class FitError(ORBError):
    """The fit failed"""
    pass

class ValidationError(ORBError):
    """An object has not the expected type, shape or length (see
    :py:mod:`orb.utils.validate`)
    """
    pass

class DeepFrameError(ORBError):
    """The deep frame of a cube cannot be found or computed"""
    pass

#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: log.py

"""Functions used to set up the logging."""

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

    
def setup_socket_logging():
    """Send the log messages of the current process to the TCP server started by
    :py:class:`orb.core.Logger` in debug mode. Used by the parallel workers.
    """
    import logging
    import logging.handlers
    rootLogger = logging.getLogger()
    rootLogger.setLevel(logging.DEBUG)
    for handler in rootLogger.handlers:
        # the workers are reused: the logging may already be set up
        if isinstance(handler, logging.handlers.SocketHandler): return
    socketHandler = logging.handlers.SocketHandler(
        'localhost',logging.handlers.DEFAULT_TCP_LOGGING_PORT)
    rootLogger.addHandler(socketHandler)

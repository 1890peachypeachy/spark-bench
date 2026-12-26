#!/bin/bash
# launchctl submit uses KeepAlive. Retire this job on its next invocation.
exec /bin/launchctl remove com.spark.lingnight1225

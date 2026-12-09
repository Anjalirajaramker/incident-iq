/*
* Copyright The OpenTelemetry Authors
* SPDX-License-Identifier: Apache-2.0
*/
package oteldemo.problempattern;

import java.util.ArrayList;
import java.util.List;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

/**
 * This class is designed to simulate a high CPU load scenario.
 * It contains methods to start and stop a specified number of worker threads designed to
 * perform CPU-intensive calculations.
 */
public class CPULoad {
    private static final Logger logger = LogManager.getLogger(CPULoad.class.getName());
    private static final int MAX_BOUNDED_THREAD_COUNT = 2;
    private static final int MAX_BOUNDED_DURATION_MS = 30_000;
    private boolean running = false;
    private final List<Logarithmizer> runningWorkers = new ArrayList<>();
    private final List<Logarithmizer> boundedWorkers = new ArrayList<>();
    private String boundedRunId = "off";
    
    private static CPULoad instance;

    /**
     * Singleton pattern to get the instance of CPULoad.
     * @return The singleton instance of CPULoad.
     */
    public static CPULoad getInstance() {
        if (instance == null) {
            instance = new CPULoad();
        }
        return instance;
    }

    /**
     * Starts or stops the CPU load generation based on the input parameter.
     * If enabled, it launches worker threads. If disabled, it stops any running threads.
     * 
     * @param enabled Flag to start (true) or stop (false) the CPU load simulation.
     */
    public void execute(Boolean enabled) {
        if (enabled) {
            if (!running) {
                spawnLoadWorkers(
                    1,
                    System.nanoTime() + MAX_BOUNDED_DURATION_MS * 1_000_000L,
                    runningWorkers);
                running = true;
                logger.info(
                    "Started one CPU worker for at most {} ms",
                    MAX_BOUNDED_DURATION_MS);
            }
        } else {
            running = false;
            stopWorkers();
        }
    }

    public synchronized void executeBounded(
        int requestedWorkers,
        int requestedDurationMs,
        String runId
    ) {
        if (runId == null || runId.isBlank() || "off".equals(runId)
            || requestedWorkers <= 0 || requestedDurationMs <= 0) {
            stopWorkers(boundedWorkers);
            boundedRunId = "off";
            return;
        }

        if (runId.equals(boundedRunId)) {
            return;
        }

        stopWorkers(boundedWorkers);
        boundedRunId = runId;
        int workerCount = Math.min(requestedWorkers, MAX_BOUNDED_THREAD_COUNT);
        int durationMs = Math.min(requestedDurationMs, MAX_BOUNDED_DURATION_MS);
        long deadlineNanos = System.nanoTime() + durationMs * 1_000_000L;
        spawnLoadWorkers(workerCount, deadlineNanos, boundedWorkers);
        logger.info(
            "Started {} bounded CPU workers for at most {} ms",
            workerCount,
            durationMs);
    }

    /**
     * Creates and starts a specified number of Logarithmizer threads to simulate CPU load.
     * 
     * @param threadCount The number of threads to be started.
     */
    private void spawnLoadWorkers(
        int threadCount,
        long deadlineNanos,
        List<Logarithmizer> workers
    ) {
        synchronized(workers) {
            for (int i = 0; i < threadCount; i++) {
                Logarithmizer logarithmizer = new Logarithmizer(deadlineNanos);
                Thread thread = new Thread(logarithmizer);
                thread.setDaemon(true);
                thread.start();
                workers.add(logarithmizer);
            }
        }
    }

    /**
     * Signals all running Logarithmizer threads to stop and clears the list of running workers.
     */
    private void stopWorkers() {
        stopWorkers(runningWorkers);
    }

    private void stopWorkers(List<Logarithmizer> workers) {
        synchronized(workers) {
            for (Logarithmizer logarithmizer : workers) {
                logarithmizer.setShouldRun(false);
            }
            workers.clear();
        }
    }

    /**
     * Inner class representing a worker focused on calculating logarithms to consume CPU resources.
     */
    private static class Logarithmizer implements Runnable {

        private volatile boolean shouldRun = true;
        private final long deadlineNanos;

        private Logarithmizer(long deadlineNanos) {
            this.deadlineNanos = deadlineNanos;
        }

        /**
         * Continuously calculates the logarithm of the current system time until
         * requested to stop.
         */
        @Override
        public void run() {
            while (shouldRun && System.nanoTime() < deadlineNanos) {
                Math.log(System.currentTimeMillis());
            }
        }

        /**
         * Sets the shouldRun flag to control whether this Logarithmizer should continue
         * to run.
         *
         * @param shouldRun A boolean flag to continue (true) or stop (false) the logarithm computation.
         */
        public void setShouldRun(boolean shouldRun) {
            this.shouldRun = shouldRun;
       }
    }
}

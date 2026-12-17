package ma.enset.nn.aspect;

import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Pointcut;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.core.annotation.Order;
import org.springframework.stereotype.Component;

import java.lang.reflect.Array;
import java.util.Arrays;

/**
 * Aspect de journalisation : trace l'entrée, le résultat ou l'exception
 * de toutes les méthodes des composants applicatifs gérés par Spring.
 *
 * Les méthodes des fonctions d'activation, appelées des milliers de fois pendant
 * l'entraînement, sont journalisées au niveau DEBUG pour ne pas saturer la sortie ;
 * les autres méthodes sont journalisées au niveau INFO.
 */
@Aspect
@Component
@Order(1)
public class LoggingAspect {

    private static final Logger log = LoggerFactory.getLogger(LoggingAspect.class);
    private static final int MAX_LOG_LENGTH = 400;
    private static final String HOT_PACKAGE_PREFIX = "ma.enset.nn.activation";

    @Pointcut("within(ma.enset.nn..*)"
            + " && !within(ma.enset.nn.aspect..*)"
            + " && !within(ma.enset.nn.security..*)"
            + " && !within(ma.enset.nn.config..*)")
    public void applicationMethods() {
    }

    @Around("applicationMethods()")
    public Object logExecution(ProceedingJoinPoint joinPoint) throws Throwable {
        String method = joinPoint.getSignature().getDeclaringType().getSimpleName()
                + "." + joinPoint.getSignature().getName();
        String arguments = formatArguments(joinPoint.getArgs());
        boolean highFrequency = isHighFrequency(joinPoint);

        trace(highFrequency, "-> {}({})", method, arguments);
        long start = System.nanoTime();
        try {
            Object result = joinPoint.proceed();
            long durationMs = (System.nanoTime() - start) / 1_000_000;
            trace(highFrequency, "<- {} = {} ({} ms)", method, formatValue(result), durationMs);
            return result;
        } catch (Throwable throwable) {
            long durationMs = (System.nanoTime() - start) / 1_000_000;
            log.warn("!! {} a levé {} : {} ({} ms)",
                    method, throwable.getClass().getSimpleName(), throwable.getMessage(), durationMs);
            throw throwable;
        }
    }

    private boolean isHighFrequency(ProceedingJoinPoint joinPoint) {
        Package declaringPackage = joinPoint.getSignature().getDeclaringType().getPackage();
        return declaringPackage != null
                && declaringPackage.getName().startsWith(HOT_PACKAGE_PREFIX);
    }

    private void trace(boolean debug, String format, Object... arguments) {
        if (debug) {
            log.debug(format, arguments);
        } else {
            log.info(format, arguments);
        }
    }

    private String formatArguments(Object[] args) {
        if (args == null || args.length == 0) {
            return "";
        }
        String[] formatted = new String[args.length];
        for (int i = 0; i < args.length; i++) {
            formatted[i] = formatValue(args[i]);
        }
        return String.join(", ", formatted);
    }

    private String formatValue(Object value) {
        if (value == null) {
            return "null";
        }
        String text;
        if (value.getClass().isArray()) {
            text = formatArray(value);
        } else {
            text = String.valueOf(value);
        }
        return text.length() > MAX_LOG_LENGTH ? text.substring(0, MAX_LOG_LENGTH) + "..." : text;
    }

    private String formatArray(Object array) {
        if (array instanceof Object[] objects) {
            return Arrays.deepToString(objects);
        }
        int length = Array.getLength(array);
        StringBuilder builder = new StringBuilder("[");
        for (int i = 0; i < length; i++) {
            if (i > 0) {
                builder.append(", ");
            }
            builder.append(Array.get(array, i));
        }
        return builder.append(']').toString();
    }
}

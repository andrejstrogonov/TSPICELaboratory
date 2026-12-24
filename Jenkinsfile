pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
        timeout(time: 90, unit: 'MINUTES')
    }

    environment {
        APP_NAME    = 'tspice-laboratory'
        VERSION     = "1.0.${BUILD_NUMBER}"
        NEXUS_URL   = 'http://host.docker.internal:8081'
        RAW_REPO    = 'pipeline-statuses'
        ART_DIR     = 'artifacts'
        PROD_NAME   = 'tspice-lab-prod'
        // Публикация в Nexus включается после его настройки: -PNEXUS_ENABLED=true
        NEXUS_ENABLED = "${env.NEXUS_ENABLED ?: 'false'}"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
                sh 'git log --oneline -3'
            }
        }

        stage('Toolchain') {
            steps {
                sh 'cargo --version && rustc --version && cargo clippy --version'
            }
        }

        stage('Format') {
            steps {
                catchError(buildResult: 'UNSTABLE', stageResult: 'UNSTABLE') {
                    sh 'cargo fmt --all -- --check'
                }
            }
        }

        stage('Clippy') {
            steps {
                catchError(buildResult: 'UNSTABLE', stageResult: 'UNSTABLE') {
                    sh 'cargo clippy --workspace --all-targets -- -D warnings'
                }
            }
        }

        stage('Test') {
            steps {
                script {
                    def hasGpu = sh(returnStatus: true, script: 'nvidia-smi >/dev/null 2>&1 || vulkaninfo --summary >/dev/null 2>&1') == 0
                    if (hasGpu) {
                        sh 'cargo test --workspace --no-fail-fast'
                    } else {
                        echo 'GPU-адаптер недоступен (headless-агент): neural/wgpu-тесты пропускаются, они покрыты на GPU-машине'
                        sh 'cargo test --workspace --no-fail-fast -- --skip neural --skip gnn --skip unet --skip warm_start --skip gpu_forward'
                    }
                }
            }
        }

        stage('Build') {
            steps {
                sh 'cargo build --release --workspace'
            }
            post {
                success {
                    sh 'mkdir -p dist && cp target/release/tspice_laboratory dist/ && ls -lh dist/'
                }
            }
        }

        stage('Docker Image') {
            steps {
                sh """
                    docker build -f Dockerfile.ci \\
                        -t ${APP_NAME}:${VERSION} \\
                        -t ${APP_NAME}:latest .
                """
            }
        }

        stage('Smoke Test') {
            steps {
                sh """
                    docker rm -f ${APP_NAME}-smoke || true
                    docker run -d --name ${APP_NAME}-smoke ${APP_NAME}:${VERSION}
                    sleep 15
                    RUNNING=\$(docker inspect -f '{{.State.Running}}' ${APP_NAME}-smoke)
                    docker logs ${APP_NAME}-smoke || true
                    docker rm -f ${APP_NAME}-smoke
                    if [ "\$RUNNING" != "true" ]; then
                        echo "Smoke test failed: container exited"
                        exit 1
                    fi
                """
            }
        }

        stage('Deploy (local production)') {
            steps {
                sh """
                    docker stop ${PROD_NAME} 2>/dev/null || true
                    docker rm -f ${PROD_NAME} 2>/dev/null || true
                    docker run -d \\
                        --name ${PROD_NAME} \\
                        --restart unless-stopped \\
                        ${APP_NAME}:${VERSION}
                    sleep 15
                    RUNNING=\$(docker inspect -f '{{.State.Running}}' ${PROD_NAME})
                    echo "Container ${PROD_NAME} running=\$RUNNING"
                    if [ "\$RUNNING" != "true" ]; then
                        docker logs ${PROD_NAME} || true
                        exit 1
                    fi
                """
            }
        }

        stage('Publish to Nexus') {
            when { expression { return env.NEXUS_ENABLED == 'true' } }
            steps {
                withCredentials([usernamePassword(credentialsId: 'nexus-credentials',
                                                  usernameVariable: 'NEXUS_USER',
                                                  passwordVariable: 'NEXUS_PASS')]) {
                    sh """
                        docker save ${APP_NAME}:${VERSION} | gzip > ${APP_NAME}-${VERSION}-image.tar.gz
                        curl --fail -sS -u "\$NEXUS_USER:\$NEXUS_PASS" \\
                            --upload-file ${APP_NAME}-${VERSION}-image.tar.gz \\
                            ${NEXUS_URL}/repository/${RAW_REPO}/${ART_DIR}/${APP_NAME}/${VERSION}/${APP_NAME}-${VERSION}-image.tar.gz
                        tar -czf ${APP_NAME}-${VERSION}-binary.tar.gz -C dist tspice_laboratory
                        curl --fail -sS -u "\$NEXUS_USER:\$NEXUS_PASS" \\
                            --upload-file ${APP_NAME}-${VERSION}-binary.tar.gz \\
                            ${NEXUS_URL}/repository/${RAW_REPO}/${ART_DIR}/${APP_NAME}/${VERSION}/${APP_NAME}-${VERSION}-binary.tar.gz
                    """
                }
            }
        }
    }

    post {
        always {
            script {
                try {
                    def statuses = [:]
                    try {
                        currentBuild.rawBuild.execution.nodes.each { node ->
                            statuses[node.displayName] = (node.result ?: 'IN_PROGRESS').toString()
                        }
                    } catch (e) {
                        echo "Could not collect stage statuses: ${e.message}"
                    }
                    // JsonOutput входит в Groovy-рантайм Jenkins и не требует
                    // плагина pipeline-utility-steps (writeJSON может отсутствовать).
                    def payload = groovy.json.JsonOutput.toJson([
                        job     : env.JOB_NAME,
                        build   : env.BUILD_NUMBER.toInteger(),
                        result  : currentBuild.currentResult,
                        version : env.VERSION,
                        commit  : sh(script: 'git rev-parse HEAD', returnStdout: true).trim(),
                        stages  : statuses
                    ])
                    writeFile file: 'build-status.json', text: payload
                    archiveArtifacts artifacts: 'build-status.json', allowEmptyArchive: true
                    try {
                        withCredentials([usernamePassword(credentialsId: 'nexus-credentials',
                                                          usernameVariable: 'NEXUS_USER',
                                                          passwordVariable: 'NEXUS_PASS')]) {
                            sh """
                                curl --fail -sS -u "\$NEXUS_USER:\$NEXUS_PASS" \\
                                    --upload-file build-status.json \\
                                    ${NEXUS_URL}/repository/${RAW_REPO}/statuses/${env.BUILD_NUMBER}/build-status.json || true
                            """
                        }
                    } catch (e) {
                        echo "Could not publish build status to Nexus: ${e.message}"
                    }
                } catch (e) {
                    echo "Could not publish build status: ${e.message}"
                }
            }
        }
        success {
            echo "SUCCESS: ${APP_NAME}:${VERSION} deployed to local production (${PROD_NAME})"
        }
        failure {
            echo "FAILURE: pipeline for ${APP_NAME}:${VERSION} failed. Check stage logs above."
        }
    }
}
